"""FastAPI entry point; all search inputs are bounded and path-free."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.dependencies import get_service
from src.api.schemas import SearchRequest, SearchResponse
from src.serving.config import Settings, load_settings
from src.serving.monitoring import ServiceMetrics, configure_logging, log_event
from src.serving.runtime import SearchService


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or load_settings()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = SearchService(config)
        app.state.slots = asyncio.Semaphore(config.values["security"]["max_inflight"])
        log_event(
            "service_started",
            ready=app.state.service.ready,
            application_version=config.values["application"]["version"],
            models=[
                row["method"]
                for row in app.state.service.available_models()
                if row["available"]
            ],
        )
        try:
            yield
        finally:
            app.state.service.close()
            log_event("service_stopped")

    app = FastAPI(
        title="MathRank",
        version=config.values["application"]["version"],
        lifespan=lifespan,
    )
    app.state.metrics = ServiceMetrics()
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def demo():
        return FileResponse(static_dir / "index.html")

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        started = time.perf_counter_ns()
        request_id = uuid4().hex[:12]
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6
            if request.url.path == "/search":
                app.state.metrics.record(
                    getattr(request.state, "selected_method", "invalid"),
                    status,
                    elapsed_ms,
                )
            log_event(
                "http_request",
                request_id=request_id,
                path=request.url.path,
                status=status,
                duration_ms=round(elapsed_ms, 3),
            )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError):
        # Validation errors can contain user input; return a fixed message.
        return JSONResponse(
            status_code=422, content={"detail": "Invalid search request"}
        )

    @app.get("/health")
    def health(service: SearchService = Depends(get_service)):
        return {
            "status": "alive",
            "uptime_seconds": round(time.monotonic() - service.started, 3),
        }

    @app.get("/ready")
    def ready(service: SearchService = Depends(get_service)):
        state = {"primary_method": "math_bm25", "methods": service.available_models()}
        if not service.ready:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", **state},
            )
        return {"status": "ready", **state}

    @app.get("/models")
    def models(service: SearchService = Depends(get_service)):
        return {"methods": service.available_models()}

    @app.get("/version")
    def version(service: SearchService = Depends(get_service)):
        return service.version_info()

    @app.get("/metrics")
    def metrics(service: SearchService = Depends(get_service)):
        return {**app.state.metrics.snapshot(), "versions": service.version_info()}

    @app.post("/search", response_model=SearchResponse)
    async def search(
        payload: SearchRequest,
        request: Request,
        service: SearchService = Depends(get_service),
    ):
        request.state.selected_method = payload.method
        limits = config.values["security"]
        text = (payload.text or "").strip()
        latex = (payload.latex or "").strip()
        if (
            len(text) > limits["max_query_chars"]
            or len(latex) > limits["max_latex_chars"]
        ):
            raise HTTPException(422, "Query exceeds configured length limit")
        if payload.top_k > limits["max_top_k"]:
            raise HTTPException(422, "top_k exceeds configured limit")
        if payload.method not in service.models:
            raise HTTPException(503, "Selected index is unavailable")
        query = text + (f"\n${latex}$" if latex else "")
        try:
            await asyncio.wait_for(
                app.state.slots.acquire(), timeout=limits["queue_timeout_seconds"]
            )
        except asyncio.TimeoutError:
            raise HTTPException(503, "Search capacity is busy") from None
        try:
            job = service.executor.submit(
                service.search, query, payload.method, payload.top_k
            )
        except Exception:
            app.state.slots.release()
            raise HTTPException(503, "Search executor is unavailable") from None
        loop = asyncio.get_running_loop()

        def release_slot(_job):
            try:
                loop.call_soon_threadsafe(app.state.slots.release)
            except RuntimeError:
                # The request loop may have stopped while bounded work finished.
                pass

        job.add_done_callback(release_slot)
        try:
            result = await asyncio.wait_for(
                asyncio.wrap_future(job), timeout=limits["request_timeout_seconds"]
            )
        except asyncio.TimeoutError:
            raise HTTPException(504, "Search timeout") from None
        except Exception as exc:
            log_event(
                "search_error", method=payload.method, error_type=type(exc).__name__
            )
            raise HTTPException(500, "Search failed") from None
        return result

    return app


app = create_app()
