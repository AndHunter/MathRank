"""FastAPI access to the initialized runtime."""

from __future__ import annotations

from fastapi import Request

from src.serving.runtime import SearchService


def get_service(request: Request) -> SearchService:
    return request.app.state.service
