"""FastAPI application factory and entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import router
from backend.config import get_settings
from backend.db.session import init_db
from backend.security.auth import API_KEY_HEADER, is_public_path, resolve_tenant


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Semantic knowledge retrieval, NLP analysis, and RAG backend.",
        lifespan=lifespan,
    )

    origins = settings.cors_origins or ["*"]
    allow_credentials = "*" not in origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def api_key_auth_middleware(request: Request, call_next):
        """Resolve the tenant for every request and reject invalid credentials."""
        cfg = get_settings()
        if cfg.auth_enabled and not is_public_path(request.url.path):
            try:
                tenant_id = resolve_tenant(request.headers.get(API_KEY_HEADER), cfg)
            except Exception as exc:
                status_code = getattr(exc, "status_code", 401)
                detail = getattr(exc, "detail", "Unauthorized")
                return JSONResponse(status_code=status_code, content={"detail": detail})
            request.state.tenant_id = tenant_id
        return await call_next(request)

    app.include_router(router)
    return app


app = create_app()
