import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi

from app.core.config import APIConfig, AppConfig, initialize_config
from app.core.version import APP_RELEASE_DATE, APP_VERSION
from app.routers.api import router as api_router
from app.routers.admin import router as admin_router
from app.routers.shopify import router as shopify_router
from app.services.async_task_manager import task_manager
from app.services.runtime_state import clear_http_clients, set_http_clients
from app.services.shopify_admin import ShopifyAdminMiddleware
from app.utils.memory_utils import release_process_memory


initialize_config()


async def _periodic_task_cleanup():
    """Clean old completed/failed task records to avoid unbounded memory growth."""
    while True:
        try:
            await asyncio.sleep(300)
            removed = task_manager.cleanup_old_tasks(max_age_hours=6)
            memory_result = await asyncio.to_thread(
                release_process_memory, clear_image_cache=True
            )
            if removed:
                print(f"🧹 定期清理：已移除 {removed} 个过期任务记录")
            if memory_result["collected"]:
                print(f"🧹 内存整理：回收 {memory_result['collected']} 个对象")
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"⚠️ 任务清理出错: {e}")


@asynccontextmanager
async def app_lifespan(app: FastAPI):
    limits = httpx.Limits(max_keepalive_connections=10, max_connections=20)
    http_client = httpx.AsyncClient(timeout=60.0, limits=limits)
    long_http_client = httpx.AsyncClient(timeout=300.0, limits=limits)
    app.state.http_client = http_client
    app.state.long_http_client = long_http_client
    set_http_clients(http_client, long_http_client)
    cleanup_task = asyncio.create_task(_periodic_task_cleanup())
    from app.services.shopify_customers import worker
    customer_sync_task = asyncio.create_task(worker())
    from app.services.task_list_index import worker as index_worker
    task_index_worker = asyncio.create_task(index_worker())
    from app.services.task_recycle_bin import worker as recycle_worker
    task_recycle_worker = asyncio.create_task(recycle_worker())
    try:
        yield
    finally:
        task_recycle_worker.cancel()
        await task_recycle_worker
        task_index_worker.cancel()
        await task_index_worker
        cleanup_task.cancel()
        customer_sync_task.cancel()
        await customer_sync_task
        clear_http_clients()
        await http_client.aclose()
        await long_http_client.aclose()
        await asyncio.to_thread(release_process_memory, clear_image_cache=True)


app = FastAPI(
    title=f"AI Image Generation API v{APP_VERSION} ({APP_RELEASE_DATE})",
    description=(
        "AI图像生成API服务 - 支持多种模型，异步高并发处理，支持20个并发能力 "
        f"(版本: {APP_VERSION}, 发布日期: {APP_RELEASE_DATE})"
    ),
    version=APP_VERSION,
    lifespan=app_lifespan,
)


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    openapi_schema["info"]["x-release-date"] = APP_RELEASE_DATE
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi

app.add_middleware(
    CORSMiddleware,
    allow_origins=AppConfig.CORS_ORIGINS,
    allow_origin_regex=AppConfig.CORS_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
app.add_middleware(ShopifyAdminMiddleware)
from app.routers.admin_frontend import router as admin_frontend_router, DIST as admin_dist
from fastapi.staticfiles import StaticFiles
app.mount("/admin/assets", StaticFiles(directory=str(admin_dist), check_dir=False), name="admin-assets")
app.include_router(admin_frontend_router)
from app.routers.order_management import router as order_management_router
app.include_router(order_management_router)
app.include_router(admin_router)
from app.routers.language_settings import router as language_settings_router, LanguageMiddleware
app.include_router(language_settings_router)
app.add_middleware(LanguageMiddleware)
from app.routers.watermark_settings import internal_router as internal_watermark_router
app.include_router(internal_watermark_router)
app.include_router(shopify_router)

if APIConfig.REPLICATE_API_TOKEN:
    import os

    os.environ["REPLICATE_API_TOKEN"] = APIConfig.REPLICATE_API_TOKEN
