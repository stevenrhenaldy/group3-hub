"""In-memory stand-ins for R2 and Kaggle, matching hub.storage.Storage / hub.kaggle_sync.KaggleClient."""

from __future__ import annotations

import base64
from datetime import datetime, timezone

from hub.kaggle_sync import RawSubmission


class FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, int] = {}  # key -> size

    def head(self, key: str) -> int | None:
        return self.objects.get(key)

    def presign_put(self, key: str, sha256_hex: str, size: int) -> tuple[str, dict[str, str]]:
        b64 = base64.b64encode(bytes.fromhex(sha256_hex)).decode()
        return f"https://r2.test/put/{key}", {"x-amz-checksum-sha256": b64, "Content-Length": str(size)}

    def presign_get(self, key: str) -> str:
        return f"https://r2.test/get/{key}"


class FakeKaggle:
    def __init__(self, hub_user: str) -> None:
        self.hub_user = hub_user
        self.submissions: list[RawSubmission] = []
        self.files: dict[int, str] = {}  # kaggle ref -> submitted CSV text
        self.downloads: list[int] = []  # refs whose file the hub downloaded
        self.fail_with: Exception | None = None
        self.download_fails_with: Exception | None = None

    def list_submissions(self, competition: str) -> list[RawSubmission]:
        if self.fail_with:
            raise self.fail_with
        return list(self.submissions)

    def download_submission(self, ref: int) -> str:
        self.downloads.append(ref)
        if self.download_fails_with:
            raise self.download_fails_with
        return self.files[ref]

    def add(self, user: str, description: str, file_name: str = "sub.csv", *,
            status: str = "COMPLETE", score: float | None = None, when: datetime | None = None,
            csv: str = "") -> RawSubmission:
        raw = RawSubmission(
            ref=len(self.submissions) + 1,
            date=when or datetime.now(timezone.utc),
            submitted_by=user,
            description=description,
            file_name=file_name,
            status=status,
            public_score=score,
        )
        self.submissions.append(raw)
        self.files[raw.ref] = csv
        return raw
