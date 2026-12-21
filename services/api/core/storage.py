from typing import Any, List, Optional

import boto3
from botocore.client import Config

from services.api.core.config import settings
from services.api.core.logging import logger


class StorageManager:
    def __init__(self):
        self.s3_client: Optional[Any] = None

    def connect(self):
        try:
            endpoint = (
                f"http://{settings.MINIO_ENDPOINT}"
                if not settings.MINIO_SECURE
                else f"https://{settings.MINIO_ENDPOINT}"
            )
            self.s3_client = boto3.client(
                "s3",
                endpoint_url=endpoint,
                aws_access_key_id=settings.MINIO_ACCESS_KEY,
                aws_secret_access_key=settings.MINIO_SECRET_KEY,
                config=Config(
                    signature_version="s3v4",
                    connect_timeout=2,
                    read_timeout=2,
                    retries={"max_attempts": 1},
                ),
                verify=settings.MINIO_SECURE,
            )
            self.s3_client.list_buckets()
            logger.info(
                "Successfully established MinIO/S3 connection and verified bucket list API."
            )
        except Exception as e:
            logger.error(f"S3/MinIO connection failed: {e}")
            raise e

    def disconnect(self):
        if self.s3_client is not None:
            try:
                close_fn = getattr(self.s3_client, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception as e:
                logger.warning(f"Error closing MinIO/S3 client: {e}")
            finally:
                self.s3_client = None
                logger.info("MinIO/S3 storage client disconnected.")

    def ensure_buckets(self, buckets: Optional[List[str]] = None) -> List[str]:
        if not self.s3_client:
            return []
        targets = buckets or ["protea-artifacts", "mlflow-artifacts"]
        existing = {b["Name"] for b in self.s3_client.list_buckets().get("Buckets", [])}
        created: List[str] = []
        for bucket in targets:
            if bucket not in existing:
                self.s3_client.create_bucket(Bucket=bucket)
                created.append(bucket)
        return created

    def check_health(self) -> bool:
        if not self.s3_client:
            return False
        try:
            self.s3_client.list_buckets()
            return True
        except Exception as e:
            logger.error(f"S3/MinIO health check failed: {e}")
            return False


storage_client = StorageManager()
