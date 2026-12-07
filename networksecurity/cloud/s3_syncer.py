import shutil
import subprocess
import sys

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging


class S3Sync:
    def sync_folder_to_s3(self, folder: str, aws_bucket_url: str) -> None:
        """Runs: aws s3 sync <folder> <aws_bucket_url>
        Uploads new and changed files. It never deletes anything in the bucket."""
        try:
            if shutil.which("aws") is None:
                raise Exception("AWS CLI not found. Install it and run 'aws configure'.")

            logging.info(f"Syncing {folder} to {aws_bucket_url}")
            result = subprocess.run(
                ["aws", "s3", "sync", folder, aws_bucket_url],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise Exception(f"aws s3 sync failed: {result.stderr.strip()}")

            logging.info(f"Sync finished: {aws_bucket_url}")
        except Exception as e:
            raise NetworkSecurityException(e, sys)