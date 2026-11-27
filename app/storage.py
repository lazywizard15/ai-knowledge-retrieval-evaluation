from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol
from .retrieval import chunk_text


class ObjectStoreClient(Protocol):
    def get_text(self, bucket: str, key: str) -> str: ...


@dataclass(frozen=True)
class LoadedDocument:
    source: str
    chunks: list[str]


class S3CompatibleDocumentLoader:
    """Small adapter boundary for S3-compatible object storage.

    Production code can supply a boto3-backed client. Tests use an in-memory client,
    keeping ingestion behavior reproducible without cloud credentials.
    """

    def __init__(self, client: ObjectStoreClient, bucket: str):
        self.client = client
        self.bucket = bucket

    def load(self, key: str, max_words: int = 90) -> LoadedDocument:
        text = self.client.get_text(self.bucket, key)
        return LoadedDocument(source=f"s3://{self.bucket}/{key}", chunks=chunk_text(text, max_words=max_words))
