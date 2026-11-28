
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from config.config import StorageConfig
import asyncio
from concurrent.futures import ThreadPoolExecutor
import re
import os
import tempfile
import httpx
from pathlib import Path
from urllib.parse import urlparse
from app.utils.logger_utils import logger


class Storage:
    class Aws:
        @staticmethod
        async def upload(
            source_path: str,
            destination_path: str = StorageConfig.PathConfig.DOCUMENTS_PATH,
            bucket_name: str = StorageConfig.Aws.DEFAULT_BUCKET,
            aws_access_key_id: str = StorageConfig.Aws.AWS_ACCESS_KEY_ID,
            aws_secret_access_key: str = StorageConfig.Aws.AWS_SECRET_ACCESS_KEY,
            region_name: str = StorageConfig.Aws.AWS_REGION
        ) -> str:
            """
            Async upload a file from a local path to an AWS S3 bucket.

            Args:
                source_path (str): Local path to the source file to upload.
                destination_path (str): S3 object key (path/filename in bucket).
                bucket_name (str): S3 bucket name.
                aws_access_key_id (str, optional): AWS Access Key.
                aws_secret_access_key (str, optional): AWS Secret Key.
                region_name (str, optional): AWS region.

            Returns:
                str: Public URL or S3 object URI after upload.

            Raises:
                Exception: If upload fails.
            """
            loop = asyncio.get_event_loop()
            try:
                bucket = bucket_name
                if not bucket:
                    raise ValueError("S3 bucket name must be provided either as argument or via AWS_S3_BUCKET env.")

                def _blocking_upload():
                    s3_client = boto3.client(
                        's3',
                        aws_access_key_id=aws_access_key_id,
                        aws_secret_access_key=aws_secret_access_key,
                        region_name=region_name
                    )
                    s3_client.upload_file(
                        Filename=source_path,
                        Bucket=bucket,
                        Key=destination_path
                    )

                executor = ThreadPoolExecutor(max_workers=1)
                await loop.run_in_executor(executor, _blocking_upload)
                object_url = f"https://{bucket}.s3.{region_name}.amazonaws.com/{destination_path}"
                return object_url
            except (BotoCoreError, ClientError) as e:
                raise Exception(f"Failed to upload to S3: {str(e)}")
        
        @staticmethod
        async def delete(
            s3_url: str,
            bucket_name: str = StorageConfig.Aws.DEFAULT_BUCKET,
            aws_access_key_id: str = StorageConfig.Aws.AWS_ACCESS_KEY_ID,
            aws_secret_access_key: str = StorageConfig.Aws.AWS_SECRET_ACCESS_KEY,
            region_name: str = StorageConfig.Aws.AWS_REGION
        ) -> bool:
            """
            Async delete a file from AWS S3 bucket using S3 URL.

            Args:
                s3_url (str): Full S3 URL (e.g., https://bucket.s3.region.amazonaws.com/path/to/file).
                bucket_name (str): S3 bucket name (optional, will be extracted from URL if not provided).
                aws_access_key_id (str, optional): AWS Access Key.
                aws_secret_access_key (str, optional): AWS Secret Key.
                region_name (str, optional): AWS region.

            Returns:
                bool: True if deletion was successful.

            Raises:
                Exception: If deletion fails.
            """
            
            loop = asyncio.get_event_loop()
            try:
                # Parse S3 URL to extract bucket and key
                # Format: https://bucket.s3.region.amazonaws.com/key
                # Or: https://s3.region.amazonaws.com/bucket/key
                parsed_url = urlparse(s3_url)
                
                # Extract bucket and key from URL
                if parsed_url.netloc.startswith('s3.'):
                    # Format: https://s3.region.amazonaws.com/bucket/key
                    path_parts = parsed_url.path.lstrip('/').split('/', 1)
                    bucket = path_parts[0] if path_parts else bucket_name
                    key = path_parts[1] if len(path_parts) > 1 else ''
                else:
                    # Format: https://bucket.s3.region.amazonaws.com/key
                    # Extract bucket from hostname
                    match = re.match(r'^([^.]+)\.s3[.]([^.]+)\.amazonaws\.com$', parsed_url.netloc)
                    if match:
                        bucket = match.group(1)
                    else:
                        bucket = bucket_name
                    key = parsed_url.path.lstrip('/')
                
                if not bucket:
                    raise ValueError("S3 bucket name must be provided either as argument or via AWS_S3_BUCKET env.")
                
                if not key:
                    raise ValueError("S3 object key could not be extracted from URL.")

                def _blocking_delete():
                    s3_client = boto3.client(
                        's3',
                        aws_access_key_id=aws_access_key_id,
                        aws_secret_access_key=aws_secret_access_key,
                        region_name=region_name
                    )
                    s3_client.delete_object(
                        Bucket=bucket,
                        Key=key
                    )

                executor = ThreadPoolExecutor(max_workers=1)
                await loop.run_in_executor(executor, _blocking_delete)
                return True
            except (BotoCoreError, ClientError) as e:
                raise Exception(f"Failed to delete from S3: {str(e)}")
        
        @staticmethod
        async def download(
            s3_url: str,
            destination_path: str,
            bucket_name: str = StorageConfig.Aws.DEFAULT_BUCKET,
            aws_access_key_id: str = StorageConfig.Aws.AWS_ACCESS_KEY_ID,
            aws_secret_access_key: str = StorageConfig.Aws.AWS_SECRET_ACCESS_KEY,
            region_name: str = StorageConfig.Aws.AWS_REGION
        ) -> str:
            """
            Download a file from S3 to a local path.

            Args:
                s3_url (str): Full S3 URL (e.g., https://bucket.s3.region.amazonaws.com/path/to/file).
                destination_path (str): Local file path to write the downloaded content to.

            Returns:
                str: destination_path after successful download.

            Raises:
                Exception: If download fails.
            """
            loop = asyncio.get_event_loop()
            try:
                parsed_url = urlparse(s3_url)
                if parsed_url.netloc.startswith('s3.'):
                    path_parts = parsed_url.path.lstrip('/').split('/', 1)
                    bucket = path_parts[0] if path_parts else bucket_name
                    key = path_parts[1] if len(path_parts) > 1 else ''
                else:
                    match = re.match(r'^([^.]+)\.s3[.]([^.]+)\.amazonaws\.com$', parsed_url.netloc)
                    bucket = match.group(1) if match else bucket_name
                    key = parsed_url.path.lstrip('/')

                if not bucket:
                    raise ValueError("S3 bucket name could not be determined from URL.")
                if not key:
                    raise ValueError("S3 object key could not be extracted from URL.")

                def _blocking_download():
                    s3_client = boto3.client(
                        's3',
                        aws_access_key_id=aws_access_key_id,
                        aws_secret_access_key=aws_secret_access_key,
                        region_name=region_name
                    )
                    s3_client.download_file(
                        Bucket=bucket,
                        Key=key,
                        Filename=destination_path
                    )

                executor = ThreadPoolExecutor(max_workers=1)
                await loop.run_in_executor(executor, _blocking_download)
                return destination_path
            except (BotoCoreError, ClientError) as e:
                raise Exception(f"Failed to download from S3: {str(e)}")

        @staticmethod
        def presign_url(
            url: str,
            expires_in: int = 3600,
            aws_access_key_id: str = StorageConfig.Aws.AWS_ACCESS_KEY_ID,
            aws_secret_access_key: str = StorageConfig.Aws.AWS_SECRET_ACCESS_KEY,
            region_name: str = StorageConfig.Aws.AWS_REGION,
        ) -> str:
            """Return a fresh presigned URL if url is an S3 URL, otherwise return as-is.

            Args:
                url: The URL to presign (non-S3 URLs are returned unchanged).
                expires_in: Presigned URL expiry in seconds (default 3600).
                aws_access_key_id: AWS Access Key.
                aws_secret_access_key: AWS Secret Key.
                region_name: AWS region.

            Returns:
                Presigned URL for S3 URLs, or the original URL for non-S3 URLs.
            """
            if not url or "amazonaws.com" not in url:
                return url
            logger.info("[presign] S3 URL detected, generating presigned URL: %s", url)
            try:
                parsed = urlparse(url)
                if parsed.netloc.startswith("s3."):
                    parts = parsed.path.lstrip("/").split("/", 1)
                    bucket = parts[0]
                    key = parts[1] if len(parts) > 1 else ""
                else:
                    match = re.match(r"^([^.]+)\.s3[.]([^.]+)\.amazonaws\.com$", parsed.netloc)
                    bucket = match.group(1) if match else StorageConfig.Aws.DEFAULT_BUCKET
                    key = parsed.path.lstrip("/")

                if not bucket or not key:
                    logger.warning("[presign] Could not extract bucket/key from URL: %s", url)
                    return url

                s3_client = boto3.client(
                    "s3",
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key,
                    region_name=region_name,
                )
                signed_url = s3_client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": bucket, "Key": key},
                    ExpiresIn=expires_in,
                )
                logger.info("[presign] Successfully presigned URL for bucket=%s key=%s", bucket, key)
                return signed_url
            except Exception as e:
                logger.warning("[presign] Failed to presign S3 URL %s: %s", url, e)
                return url

    @classmethod
    async def download_to_temp(
        cls,
        url: str,
        suffix: str = None,
        temp_dir: str = None,
        timeout: float = 30.0,
    ) -> str:
        """Download a file from an S3 or HTTP URL to a temporary file.

        Uses Storage.Aws.download for S3 URLs (handles private buckets/auth).
        Falls back to httpx for all other URLs.

        Args:
            url: Source URL (S3 or HTTP/HTTPS).
            suffix: File extension for the temp file (e.g. '.pdf').
                    If None, auto-detected from the URL path.
            temp_dir: Optional directory for the temp file.
            timeout: HTTP request timeout in seconds (ignored for S3).

        Returns:
            Absolute path to the downloaded temp file.
        """
        if suffix is None:
            suffix = Path(urlparse(url).path).suffix.lower() or ''
        if temp_dir:
            os.makedirs(temp_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=temp_dir) as f:
            temp_path = f.name

        if 'amazonaws.com' in url:
            await cls.Aws.download(s3_url=url, destination_path=temp_path)
        else:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(url)
                response.raise_for_status()
                with open(temp_path, 'wb') as f:
                    f.write(response.content)

        return temp_path