from app.services.i18n import t
"""Persist editable watermark settings on the existing durable task volume."""
import io
import os
import re
import uuid
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field
from app.core.config import DirectoryConfig, WatermarkConfig


class WatermarkSettings(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    layout: Literal['random', 'uniform_diagonal', 'grid', 'center'] = 'uniform_diagonal'
    opacity: float = Field(default=0.35, ge=0, le=1)
    size: int = Field(default=200, ge=40, le=1000)
    angle: float = Field(default=45, ge=-180, le=180)
    gap_x: int = Field(default=80, ge=10, le=1000)
    gap_y: int = Field(default=80, ge=10, le=1000)
    watermark_mode: Literal['image', 'text'] = 'image'
    watermark_text: str = Field(default='', max_length=80)
    corner_text: str = Field(default=WatermarkConfig.CORNER_LABEL_TEXT, max_length=200)
    corner_position: Literal['top_right', 'top_left'] = 'top_right'
    corner_enabled: bool = True
    brand_enabled: bool = True
    brand_mode: Literal['image', 'text'] = 'image'
    brand_text: str = Field(default='', max_length=80)
    brand_scale: float = Field(default=0.30, ge=0.05, le=0.6)
    brand_opacity: float = Field(default=0.8, ge=0, le=1)
    watermark_asset: str = ''
    brand_asset: str = ''


def normalize_shop_slug(shop_domain: str) -> str:
    """Return a safe directory name for a Shopify shop domain."""
    raw = str(shop_domain or '').strip().lower()
    raw = re.sub(r'^https?://', '', raw).split('/')[0].strip()
    if not raw or '..' in raw or '/' in raw or '\\' in raw:
        raise ValueError('Invalid shop domain')
    slug = re.sub(r'[^a-z0-9.-]', '_', raw).strip('._-')
    if not slug or len(slug) > 128:
        raise ValueError('Invalid shop domain')
    return slug


def settings_path():
    return Path(DirectoryConfig.TASKS_DIR) / '.watermark-settings.json'


def assets_dir():
    return Path(DirectoryConfig.TASKS_DIR) / '.watermark-assets'


def shop_settings_dir(shop_domain: str) -> Path:
    slug = normalize_shop_slug(shop_domain)
    return Path(DirectoryConfig.TASKS_DIR) / '.shop-settings' / slug


def shop_settings_path(shop_domain: str) -> Path:
    return shop_settings_dir(shop_domain) / 'watermark-settings.json'


def shop_assets_dir(shop_domain: str) -> Path:
    return shop_settings_dir(shop_domain) / 'assets'


def default_settings():
    c = WatermarkConfig
    return WatermarkSettings(layout='center' if c.STYLE == 'center' else c.TILED_LAYOUT,
        opacity=c.CENTER_LOGO_OPACITY if c.STYLE == 'center' else c.TILED_LOGO_OPACITY,
        size=round(c.TILED_LOGO_WIDTH * c.TILED_LOGO_SCALE), angle=c.TILED_ANGLE,
        gap_x=max(10, c.TILED_GAP_X), gap_y=max(10, c.TILED_GAP_Y),
        brand_scale=c.BRAND_LOGO_SCALE, brand_opacity=c.BRAND_LOGO_OPACITY,
        corner_position='top_left')


def load_settings():
    if not settings_path().exists():
        return default_settings()
    # Do not silently discard saved settings on corruption.
    return WatermarkSettings.model_validate_json(settings_path().read_text('utf-8'))


def load_shop_settings(shop_domain: str):
    if not shop_domain:
        return None
    try:
        path = shop_settings_path(shop_domain)
    except ValueError:
        return None
    if not path.exists():
        return None
    return WatermarkSettings.model_validate_json(path.read_text('utf-8'))


def _atomic_write_settings(path: Path, settings: WatermarkSettings):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{uuid.uuid4().hex}.tmp')
    temporary.write_text(settings.model_dump_json(indent=2), encoding='utf-8')
    os.replace(temporary, path)


def save_settings(settings):
    _atomic_write_settings(settings_path(), settings)


def save_shop_settings(shop_domain: str, settings: WatermarkSettings) -> Path:
    path = shop_settings_path(shop_domain)
    _atomic_write_settings(path, settings)
    return path


def _validate_asset_name(name: str):
    if len(name) != 36 or not name.endswith('.png') or any(c not in '0123456789abcdef' for c in name[:-4]):
        raise ValueError('Invalid watermark asset')


def asset_path(settings, kind, shop_domain: str = ''):
    name = settings.watermark_asset if kind == 'watermark' else settings.brand_asset
    if name:
        _validate_asset_name(name)
        if shop_domain:
            candidate = shop_assets_dir(shop_domain) / name
            if candidate.is_file():
                return candidate
        return assets_dir() / name
    return Path(WatermarkConfig.LOGO_PATH if kind == 'watermark' else WatermarkConfig.BRAND_LOGO_PATH)


def _store_asset_in_dir(target_dir: Path, content: bytes) -> str:
    if not content or len(content) > 5 * 1024 * 1024:
        raise ValueError(t('watermark.file_too_large'))
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in {'PNG', 'JPEG', 'WEBP'} or image.width * image.height > 16000000:
                raise ValueError(t('watermark.invalid_dimensions'))
            image.load()
            name = uuid.uuid4().hex + '.png'
            target_dir.mkdir(parents=True, exist_ok=True)
            image.convert('RGBA').save(target_dir / name, 'PNG')
            return name
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError(t('watermark.invalid_image')) from error


def store_asset(content):
    return _store_asset_in_dir(assets_dir(), content)


def store_shop_asset(shop_domain: str, content: bytes) -> str:
    return _store_asset_in_dir(shop_assets_dir(shop_domain), content)


def runtime_config(settings=None, shop_domain: str = ''):
    effective_shop = ''
    if settings is None and shop_domain:
        shop_loaded = load_shop_settings(shop_domain)
        if shop_loaded is not None:
            settings = shop_loaded
            effective_shop = shop_domain

    if settings is None and not settings_path().exists():
        class Existing(WatermarkConfig):
            CORNER_ENABLED = True
            BRAND_ENABLED = True
            CORNER_POSITION = 'top_left'
            WATERMARK_MODE = 'image'
            WATERMARK_TEXT = ''
            BRAND_MODE = 'image'
            BRAND_TEXT = ''
            SHOP_DOMAIN = shop_domain or ''
        return Existing
    s = settings or load_settings()
    # A fresh class per render avoids changing shared state during concurrent jobs.
    class Snapshot(WatermarkConfig):
        pass
    c = Snapshot
    c.LOGO_PATH = str(asset_path(s, 'watermark', effective_shop))
    c.BRAND_LOGO_PATH = str(asset_path(s, 'brand', effective_shop))
    c.WATERMARK_MODE = s.watermark_mode
    c.WATERMARK_TEXT = s.watermark_text
    c.BRAND_MODE = s.brand_mode
    c.BRAND_TEXT = s.brand_text
    c.SHOP_DOMAIN = effective_shop or shop_domain or ''
    c.STYLE = 'center' if s.layout == 'center' else 'tiled'
    c.TILED_LAYOUT = 'uniform_diagonal' if s.layout in {'grid', 'uniform_diagonal'} else 'random'
    c.TILED_LOGO_WIDTH, c.TILED_LOGO_SCALE = s.size, 1.0
    c.TILED_LOGO_OPACITY = c.CENTER_LOGO_OPACITY = s.opacity
    c.TILED_ANGLE = 0 if s.layout == 'grid' else s.angle
    c.DEFAULT_ANGLE = s.angle
    c.DEFAULT_STEP = s.size + s.gap_x
    c.TILED_GAP_X, c.TILED_GAP_Y = s.gap_x, s.gap_y
    c.TILED_ROW_OFFSET = 0 if s.layout == 'grid' else 0.5
    c.CORNER_LABEL_TEXT, c.CORNER_POSITION = s.corner_text, s.corner_position
    c.CORNER_ENABLED, c.BRAND_ENABLED = s.corner_enabled, s.brand_enabled
    c.BRAND_LOGO_SCALE, c.BRAND_LOGO_OPACITY = s.brand_scale, s.brand_opacity
    return c
