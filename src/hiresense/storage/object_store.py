"""S3-compatible raw object storage with local filesystem substitute."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hiresense.config import Settings


@dataclass(frozen=True)
class ObjectMetadata:
    bucket: str
    key: str
    sha256: str
    byte_size: int
    content_type: str
    stored_at: str


class ObjectStore(ABC):
    """Abstract S3-style immutable object storage interface."""

    @abstractmethod
    def put_object(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        metadata: dict[str, str] | None = None,
    ) -> ObjectMetadata:
        """Store immutable bytes under key and return metadata."""

    @abstractmethod
    def get_object(self, key: str) -> bytes:
        """Read bytes for the given key."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if object exists."""

    @abstractmethod
    def list_objects(self, prefix: str = "") -> list[str]:
        """List stored object keys matching prefix."""

    def put_file(
        self,
        key: str,
        local_path: Path,
        content_type: str = "application/octet-stream",
        metadata: dict[str, str] | None = None,
    ) -> ObjectMetadata:
        return self.put_object(
            key=key,
            data=local_path.read_bytes(),
            content_type=content_type,
            metadata=metadata,
        )


class LocalS3Store(ObjectStore):
    """Content-addressed local S3-style bucket store with JSON sidecar manifests."""

    def __init__(self, root_dir: Path, bucket: str = "hiresense-raw") -> None:
        self.root_dir = Path(root_dir)
        self.bucket = bucket
        self.bucket_dir = self.root_dir / bucket
        self.bucket_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, key: str) -> Path:
        clean = key.lstrip("/").replace("\\", "/")
        if ".." in clean.split("/"):
            raise ValueError(f"Unsafe object key: {key!r}")
        return self.bucket_dir / clean

    def put_object(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        metadata: dict[str, str] | None = None,
    ) -> ObjectMetadata:
        path = self._safe_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        sha256 = hashlib.sha256(data).hexdigest()
        stored_at = datetime.now(UTC).isoformat()

        # Immutable write: skip rewrite if exact bytes already exist
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)

        sidecar = path.with_name(path.name + ".meta.json")
        sidecar_payload = {
            "bucket": self.bucket,
            "key": key,
            "sha256": sha256,
            "byte_size": len(data),
            "content_type": content_type,
            "stored_at": stored_at,
            "metadata": metadata or {},
        }
        sidecar.write_text(json.dumps(sidecar_payload, indent=2), encoding="utf-8")

        return ObjectMetadata(
            bucket=self.bucket,
            key=key,
            sha256=sha256,
            byte_size=len(data),
            content_type=content_type,
            stored_at=stored_at,
        )

    def get_object(self, key: str) -> bytes:
        path = self._safe_path(key)
        if not path.exists():
            raise FileNotFoundError(f"s3://{self.bucket}/{key}")
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return self._safe_path(key).exists()

    def list_objects(self, prefix: str = "") -> list[str]:
        norm_prefix = prefix.lstrip("/").replace("\\", "/")
        keys: list[str] = []
        for p in self.bucket_dir.rglob("*"):
            if p.is_file() and not p.name.endswith(".meta.json") and not p.name.endswith(".tmp"):
                rel = p.relative_to(self.bucket_dir).as_posix()
                if rel.startswith(norm_prefix):
                    keys.append(rel)
        return sorted(keys)


class Boto3S3Store(ObjectStore):
    """Production S3 / MinIO backend powered by boto3."""

    def __init__(
        self,
        bucket: str,
        endpoint_url: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        region: str = "us-east-1",
    ) -> None:
        import boto3
        from botocore.exceptions import ClientError

        self.bucket = bucket
        self._client_error = ClientError
        kwargs: dict[str, object] = {"region_name": region}
        if endpoint_url:
            kwargs["endpoint_url"] = endpoint_url
        if access_key_id:
            kwargs["aws_access_key_id"] = access_key_id
        if secret_access_key:
            kwargs["aws_secret_access_key"] = secret_access_key
        self._s3 = boto3.client("s3", **kwargs)
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self._s3.head_bucket(Bucket=self.bucket)
        except self._client_error:
            self._s3.create_bucket(Bucket=self.bucket)

    def put_object(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        metadata: dict[str, str] | None = None,
    ) -> ObjectMetadata:
        sha256 = hashlib.sha256(data).hexdigest()
        stored_at = datetime.now(UTC).isoformat()
        s3_meta = {k: str(v) for k, v in (metadata or {}).items()}
        s3_meta["sha256"] = sha256
        self._s3.put_object(
            Bucket=self.bucket,
            Key=key.lstrip("/"),
            Body=data,
            ContentType=content_type,
            Metadata=s3_meta,
        )
        return ObjectMetadata(
            bucket=self.bucket,
            key=key.lstrip("/"),
            sha256=sha256,
            byte_size=len(data),
            content_type=content_type,
            stored_at=stored_at,
        )

    def get_object(self, key: str) -> bytes:
        resp = self._s3.get_object(Bucket=self.bucket, Key=key.lstrip("/"))
        return bytes(resp["Body"].read())

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self.bucket, Key=key.lstrip("/"))
            return True
        except self._client_error:
            return False

    def list_objects(self, prefix: str = "") -> list[str]:
        paginator = self._s3.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix.lstrip("/")):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return sorted(keys)


def build_object_store(settings: Settings) -> ObjectStore:
    """Factory creating local S3-style store or boto3 S3/MinIO store."""
    if settings.object_store_backend == "s3":
        return Boto3S3Store(
            bucket=settings.s3_bucket,
            endpoint_url=settings.s3_endpoint_url,
            access_key_id=settings.s3_access_key_id,
            secret_access_key=settings.s3_secret_access_key,
            region=settings.s3_region,
        )
    return LocalS3Store(root_dir=settings.object_store_local_dir, bucket=settings.s3_bucket)
