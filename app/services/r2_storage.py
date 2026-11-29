import json
import mimetypes
import os
import posixpath
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urlparse


R2_METADATA_FILENAME = "cdn_uploads.json"
PUBLIC_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class R2StorageConfig:
    account_id: str
    access_key_id: str
    secret_access_key: str
    bucket: str
    public_base_url: str
    # Keep the CDN URL structure identical to the backend's local public URL:
    # /taskfile/{task_id}/{filename}.  This makes both sources interchangeable.
    prefix: str = "taskfile"
    enabled: bool = True

    @classmethod
    def from_env(cls) -> "R2StorageConfig":
        return cls(
            account_id=os.getenv("CLOUDFLARE_R2_ACCOUNT_ID", "").strip(),
            access_key_id=os.getenv("CLOUDFLARE_R2_ACCESS_KEY_ID", "").strip(),
            secret_access_key=os.getenv(
                "CLOUDFLARE_R2_SECRET_ACCESS_KEY", ""
            ).strip(),
            bucket=os.getenv("CLOUDFLARE_R2_BUCKET", "").strip(),
            public_base_url=os.getenv(
                "CLOUDFLARE_R2_PUBLIC_BASE_URL", ""
            ).strip().rstrip("/"),
            prefix=os.getenv("CLOUDFLARE_R2_PREFIX", "taskfile")
            .strip()
            .strip("/"),
            enabled=_env_bool("CLOUDFLARE_R2_ENABLED", True),
        )

    @property
    def is_configured(self) -> bool:
        return self.enabled and all(
            (
                self.account_id,
                self.access_key_id,
                self.secret_access_key,
                self.bucket,
                self.public_base_url,
            )
        )

    @property
    def endpoint_url(self) -> str:
        return f"https://{self.account_id}.r2.cloudflarestorage.com"


def is_cdn_task_image_url(url: str) -> bool:
    filename = unquote(os.path.basename(urlparse(str(url)).path)).lower()
    stem, extension = os.path.splitext(filename)
    is_watermarked_preview = stem.endswith("_watermark")
    is_generated_original = stem.startswith("output_cropped_original_")
    return (
        is_watermarked_preview or is_generated_original
    ) and extension in PUBLIC_IMAGE_EXTENSIONS


def _build_task_r2_prefix(base_prefix: str, task_id: str, shop_domain: str = "") -> tuple[str, str]:
    """Build the R2 prefix for a task.

    When `shop_domain` is supplied (multi-tenant Shopify App), objects are grouped
    under `{base_prefix}/shops/{shop_slug}/{task_id}/`. When empty (legacy / single-store
    requests), keeps the exact legacy layout `{base_prefix}/{task_id}/`.
    """
    shop_slug = ""
    if shop_domain and str(shop_domain).strip():
        from app.services.watermark_settings import normalize_shop_slug

        try:
            shop_slug = normalize_shop_slug(shop_domain)
        except ValueError:
            shop_slug = ""

    if shop_slug:
        return posixpath.join(base_prefix, "shops", shop_slug, task_id), shop_slug
    return posixpath.join(base_prefix, task_id), ""


def upload_public_task_images(
    task_id: str,
    task_dir: str,
    local_urls: list[str],
    *,
    shop_domain: str = "",
    config: R2StorageConfig | None = None,
    s3_client=None,
) -> dict[str, str]:
    """Upload generated originals and watermarked previews to the task CDN."""
    config = config or R2StorageConfig.from_env()
    if not config.is_configured:
        return {}

    if s3_client is None:
        import boto3

        s3_client = boto3.client(
            "s3",
            endpoint_url=config.endpoint_url,
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name="auto",
        )

    resolved_task_dir = Path(task_dir).resolve()
    task_r2_prefix, shop_slug = _build_task_r2_prefix(
        config.prefix, task_id, shop_domain
    )
    mapping: dict[str, str] = {}
    for local_url in local_urls:
        if not is_cdn_task_image_url(local_url):
            continue
        filename = unquote(os.path.basename(urlparse(local_url).path))
        source = Path(resolved_task_dir, filename).resolve()
        try:
            source.relative_to(resolved_task_dir)
        except ValueError:
            continue
        if not source.is_file():
            continue

        key = posixpath.join(task_r2_prefix, filename)
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        s3_client.upload_file(
            str(source),
            config.bucket,
            key,
            ExtraArgs={
                "ContentType": content_type,
                "CacheControl": "public, max-age=31536000, immutable",
            },
        )
        mapping[local_url] = (
            f"{config.public_base_url}/{quote(key, safe='/')}"
        )

    if mapping:
        _write_r2_mapping(
            resolved_task_dir,
            mapping,
            shop_slug=shop_slug,
            r2_prefix=task_r2_prefix + "/",
        )
    return mapping


def _read_r2_metadata(task_dir: str | Path) -> dict:
    metadata_path = Path(task_dir, R2_METADATA_FILENAME)
    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def read_r2_mapping(task_dir: str | Path) -> dict[str, str]:
    payload = _read_r2_metadata(task_dir)
    files = payload.get("files", {})
    return files if isinstance(files, dict) else {}


def replace_with_cdn_urls(
    local_urls: list[str], mapping: dict[str, str]
) -> list[str]:
    return [mapping.get(url, url) for url in local_urls]


def _write_r2_mapping(
    task_dir: Path,
    mapping: dict[str, str],
    *,
    shop_slug: str = "",
    r2_prefix: str = "",
) -> None:
    metadata_path = Path(task_dir, R2_METADATA_FILENAME)
    existing_meta = _read_r2_metadata(task_dir)
    existing_files = existing_meta.get("files", {})
    if not isinstance(existing_files, dict):
        existing_files = {}
    existing_files.update(mapping)
    payload = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "shop_domain": shop_slug or existing_meta.get("shop_domain", ""),
        "r2_prefix": r2_prefix or existing_meta.get("r2_prefix", ""),
        "files": existing_files,
    }
    temporary_path = metadata_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    os.replace(temporary_path, metadata_path)


def delete_task_images(task_id, task_dir, *, shop_domain: str = "", config=None, s3_client=None):
    """Delete only the exact task prefix; keep the recycle marker on any failure."""
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,159}', task_id):
        raise ValueError('invalid_task_id')
    config = config or R2StorageConfig.from_env()
    if not config.is_configured:
        if read_r2_mapping(task_dir): raise RuntimeError('r2_configuration_required')
        return

    meta = _read_r2_metadata(task_dir)
    stored_prefix = str(meta.get("r2_prefix") or "").strip()
    expected_root = (config.prefix.strip("/") + "/") if config.prefix.strip("/") else ""
    if (
        stored_prefix
        and stored_prefix.startswith(expected_root)
        and stored_prefix.endswith(f"/{task_id}/")
        and ".." not in stored_prefix
    ):
        prefix = stored_prefix
    else:
        resolved_prefix, _ = _build_task_r2_prefix(
            config.prefix,
            task_id,
            shop_domain or str(meta.get("shop_domain") or ""),
        )
        prefix = resolved_prefix + "/"

    if s3_client is None:
        import boto3
        from botocore.config import Config
        s3_client = boto3.client('s3', endpoint_url=config.endpoint_url,
            aws_access_key_id=config.access_key_id, aws_secret_access_key=config.secret_access_key,
            region_name='auto', config=Config(connect_timeout=10, read_timeout=30, retries={'max_attempts': 2}))
    paginator = s3_client.get_paginator('list_objects_v2')
    for page in paginator.paginate(Bucket=config.bucket, Prefix=prefix):
        keys = [item['Key'] for item in page.get('Contents', [])]
        if any(not key.startswith(prefix) for key in keys): raise RuntimeError('unexpected_r2_key')
        for start in range(0, len(keys), 1000):
            response = s3_client.delete_objects(Bucket=config.bucket,
                Delete={'Objects': [{'Key': key} for key in keys[start:start+1000]], 'Quiet': True})
            if response.get('Errors'): raise RuntimeError('r2_delete_failed')


def delete_shop_images(shop_domain: str, *, config=None, s3_client=None) -> int:
    """Delete all R2 objects under `{prefix}/shops/{shop_slug}/` (e.g. for GDPR shop/redact)."""
    from app.services.watermark_settings import normalize_shop_slug

    shop_slug = normalize_shop_slug(shop_domain)
    config = config or R2StorageConfig.from_env()
    if not config.is_configured:
        return 0
    prefix = posixpath.join(config.prefix, "shops", shop_slug) + "/"
    if s3_client is None:
        import boto3
        from botocore.config import Config
        s3_client = boto3.client('s3', endpoint_url=config.endpoint_url,
            aws_access_key_id=config.access_key_id, aws_secret_access_key=config.secret_access_key,
            region_name='auto', config=Config(connect_timeout=10, read_timeout=30, retries={'max_attempts': 2}))
    deleted = 0
    paginator = s3_client.get_paginator('list_objects_v2')
    for page in paginator.paginate(Bucket=config.bucket, Prefix=prefix):
        keys = [item['Key'] for item in page.get('Contents', [])]
        if any(not key.startswith(prefix) for key in keys):
            raise RuntimeError('unexpected_r2_key')
        for start in range(0, len(keys), 1000):
            batch = keys[start:start+1000]
            response = s3_client.delete_objects(Bucket=config.bucket,
                Delete={'Objects': [{'Key': key} for key in batch], 'Quiet': True})
            if response.get('Errors'):
                raise RuntimeError('r2_delete_failed')
            deleted += len(batch)
    return deleted
