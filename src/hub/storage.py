"""Cloudflare R2 (S3-compatible) access for model weights. Members never see these keys.

Public interface (implement exactly):

    FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
    SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
    MAX_BYTES = 2 * 1024**3
    PUT_EXPIRES = 900; GET_EXPIRES = 3600

    object_key(exp_id, sha256, filename) -> str
        "weights/<owner>/<exp_id>/<sha256>/<filename>", owner = exp_id.split("-", 1)[0]

    class StorageNotConfigured(RuntimeError)   raised on first use when HUB_R2_* are incomplete

    class Storage
        __init__(self, settings: Settings, client=None)   (boto3 client is created lazily)
            client=None -> boto3.client("s3", endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
            aws_access_key_id, aws_secret_access_key, region_name="auto",
            config=botocore.config.Config(signature_version="s3v4",
                   request_checksum_calculation="when_required",
                   response_checksum_validation="when_required")).
            `client` is injectable for tests.
        head(self, key) -> int | None         object size, None if missing (404/NoSuchKey/NotFound);
                                              other errors propagate
        presign_put(self, key, sha256_hex, size) -> tuple[str, dict[str, str]]
            generate_presigned_url("put_object", Params={Bucket, Key, ContentLength: size,
            ChecksumSHA256: <base64 of bytes.fromhex(sha256_hex)>}, ExpiresIn=PUT_EXPIRES).
            Returns (url, headers) where headers = {"x-amz-checksum-sha256": <base64>,
            "Content-Length": str(size)} — the client must send exactly these.
        presign_get(self, key) -> str         ExpiresIn=GET_EXPIRES

    sha256_b64(sha256_hex) -> str            base64 of the raw digest
"""

from __future__ import annotations

import base64
import re

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from hub.config import Settings

FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_BYTES = 2 * 1024**3
PUT_EXPIRES = 900
GET_EXPIRES = 3600

MISSING_OBJECT_CODES = {"404", "NoSuchKey", "NotFound"}


def object_key(exp_id: str, sha256: str, filename: str) -> str:
    owner = exp_id.split("-", 1)[0]
    return f"weights/{owner}/{exp_id}/{sha256}/{filename}"


def sha256_b64(sha256_hex: str) -> str:
    return base64.b64encode(bytes.fromhex(sha256_hex)).decode("ascii")


class StorageNotConfigured(RuntimeError):
    """The HUB_R2_* settings are incomplete; weight endpoints answer 503 until they are set."""


class Storage:
    def __init__(self, settings: Settings, client=None) -> None:
        self._settings = settings
        self._bucket = settings.r2_bucket
        self._client = client  # built lazily so the hub starts even before R2 is configured

    @property
    def _s3(self):
        if self._client is None:
            s = self._settings
            if not all((s.r2_account_id, s.r2_access_key_id, s.r2_secret_access_key, s.r2_bucket)):
                raise StorageNotConfigured("R2 storage is not configured on the hub yet.")
            self._client = boto3.client(
                "s3",
                endpoint_url=f"https://{s.r2_account_id}.r2.cloudflarestorage.com",
                aws_access_key_id=s.r2_access_key_id,
                aws_secret_access_key=s.r2_secret_access_key,
                region_name="auto",
                config=Config(
                    signature_version="s3v4",
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                ),
            )
        return self._client

    def head(self, key: str) -> int | None:
        try:
            response = self._s3.head_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in MISSING_OBJECT_CODES:
                return None
            raise
        return int(response["ContentLength"])

    def presign_put(self, key: str, sha256_hex: str, size: int) -> tuple[str, dict[str, str]]:
        checksum = sha256_b64(sha256_hex)
        url = self._s3.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self._bucket,
                "Key": key,
                "ContentLength": size,
                "ChecksumSHA256": checksum,
            },
            ExpiresIn=PUT_EXPIRES,
        )
        headers = {"x-amz-checksum-sha256": checksum, "Content-Length": str(size)}
        return url, headers

    def presign_get(self, key: str) -> str:
        return self._s3.generate_presigned_url(
            "get_object", Params={"Bucket": self._bucket, "Key": key}, ExpiresIn=GET_EXPIRES
        )
