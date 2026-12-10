"""R2 storage: object keys, HEAD handling, and presigned URLs."""

from __future__ import annotations

import base64
import hashlib
from urllib.parse import parse_qs, urlsplit

import pytest
from botocore.exceptions import ClientError

from hub.storage import GET_EXPIRES, PUT_EXPIRES, Storage, object_key, sha256_b64

DIGEST = hashlib.sha256(b"model bytes").hexdigest()


class StubS3:
    """Records calls and returns canned answers instead of talking to R2."""

    def __init__(self, *, size: int = 0, error_code: str | None = None) -> None:
        self.size = size
        self.error_code = error_code
        self.calls: list[tuple[str, dict]] = []

    def head_object(self, **kwargs):
        self.calls.append(("head_object", kwargs))
        if self.error_code:
            raise ClientError({"Error": {"Code": self.error_code, "Message": "boom"}}, "HeadObject")
        return {"ContentLength": self.size}

    def generate_presigned_url(self, method, Params, ExpiresIn):
        self.calls.append((method, {"Params": Params, "ExpiresIn": ExpiresIn}))
        return f"https://signed.test/{method}"


def _storage(settings, client) -> Storage:
    configured = settings.model_copy(update={"r2_bucket": "weights-bucket"})
    return Storage(configured, client=client)


def test_object_key_uses_exp_owner():
    key = object_key("alice-001-base", DIGEST, "model_u1.pt")

    assert key == f"weights/alice/alice-001-base/{DIGEST}/model_u1.pt"


def test_sha256_b64_is_base64_of_raw_digest():
    encoded = sha256_b64(DIGEST)

    assert base64.b64decode(encoded) == bytes.fromhex(DIGEST)
    assert len(encoded) == 44


def test_head_returns_size(settings):
    stub = StubS3(size=123)

    assert _storage(settings, stub).head("weights/a") == 123
    assert stub.calls == [("head_object", {"Bucket": "weights-bucket", "Key": "weights/a"})]


@pytest.mark.parametrize("code", ["404", "NoSuchKey", "NotFound"])
def test_head_missing_object_is_none(settings, code):
    assert _storage(settings, StubS3(error_code=code)).head("weights/a") is None


def test_head_other_errors_propagate(settings):
    with pytest.raises(ClientError):
        _storage(settings, StubS3(error_code="AccessDenied")).head("weights/a")


def test_presign_put_signs_checksum_and_length(settings):
    stub = StubS3()

    url, headers = _storage(settings, stub).presign_put("weights/a", DIGEST, 4096)

    assert url == "https://signed.test/put_object"
    assert headers == {"x-amz-checksum-sha256": sha256_b64(DIGEST), "Content-Length": "4096"}
    method, call = stub.calls[0]
    assert method == "put_object"
    assert call["ExpiresIn"] == PUT_EXPIRES
    assert call["Params"] == {
        "Bucket": "weights-bucket",
        "Key": "weights/a",
        "ContentLength": 4096,
        "ChecksumSHA256": sha256_b64(DIGEST),
    }


def test_presign_get_uses_get_expiry(settings):
    stub = StubS3()

    assert _storage(settings, stub).presign_get("weights/a") == "https://signed.test/get_object"
    method, call = stub.calls[0]
    assert method == "get_object"
    assert call["ExpiresIn"] == GET_EXPIRES
    assert call["Params"] == {"Bucket": "weights-bucket", "Key": "weights/a"}


def test_real_boto3_presign_put_without_network(settings):
    real = settings.model_copy(update={
        "r2_account_id": "testaccount",
        "r2_access_key_id": "AKIAFAKEFAKEFAKEFAKE",
        "r2_secret_access_key": "fake-secret-key",
        "r2_bucket": "weights-bucket",
    })
    storage = Storage(real)

    url, headers = storage.presign_put("weights/alice/alice-001-base/x/model.pt", DIGEST, 10)

    query = parse_qs(urlsplit(url).query)
    assert "X-Amz-Signature" in query
    assert "weights/alice/alice-001-base/x/model.pt" in url
    assert headers == {"x-amz-checksum-sha256": sha256_b64(DIGEST), "Content-Length": "10"}


def test_unconfigured_storage_fails_on_use_not_on_construction(settings):
    from hub.storage import Storage, StorageNotConfigured

    storage = Storage(settings.model_copy(update={"r2_bucket": ""}))  # must not raise
    with pytest.raises(StorageNotConfigured):
        storage.head("weights/x")
