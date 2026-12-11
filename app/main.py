import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import auth, documents, health, research
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.logging import RequestLoggingMiddleware, configure_logging
from app.core.tracing import configure_tracing
from app.db.init import init_db

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        configure_tracing(cfg)
        if cfg.auto_init_db:
            init_db()
        logger.info(
            "application starting",
            extra={
                "environment": cfg.environment,
                "llm_model": cfg.llm_model,
                "llm_configured": cfg.llm_configured,
                "embedding_backend": cfg.embedding_backend,
            },
        )
        yield
        logger.info("application stopping")

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.version,
        description=(
            "Evidence-based investment research assistant: page-level retrieval, "
            "multi-agent analysis, claim verification and RBAC."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                    "request_id": request.headers.get("X-Request-ID"),
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details: list[dict[str, Any]] = []
        for error in exc.errors():
            details.append(
                {
                    "location": ".".join(str(p) for p in error.get("loc", [])),
                    "message": error.get("msg", "Invalid value"),
                    "type": error.get("type", "validation_error"),
                }
            )
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "details": details,
                }
            },
        )

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(research.router)
    try:
        from app.api.routes import evaluation

        app.include_router(evaluation.router)
    except ImportError:
        pass

    @app.get("/", tags=["meta"])
    def index() -> dict:
        return {
            "name": cfg.app_name,
            "version": cfg.version,
            "docs": "/docs",
            "health": "/health",
            "disclaimer": "Research tool, not investment advice.",
        }

    return app


app = create_app()
