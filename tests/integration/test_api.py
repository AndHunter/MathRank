"""Real FastAPI requests over tiny versioned production indexes."""

from __future__ import annotations

import copy
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.serving.config import ROOT, load_settings
from src.serving.indexing import build_index


@pytest.fixture
def settings(tmp_path):
    values = copy.deepcopy(load_settings().values)
    values["corpus"]["path"] = str(ROOT / "data/demo/problems.jsonl")
    values["index"]["root"] = str(tmp_path / "indices")
    path = tmp_path / "production.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return load_settings(path)


def test_api_health_readiness_and_search(settings):
    build_index(settings, "math_bm25")
    build_index(settings, "symbolic")
    with TestClient(create_app(settings)) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "MathRank" in page.text and "Compare all available methods" in page.text
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/style.css").status_code == 200
        assert client.get("/static/vendor/katex/katex.min.js").status_code == 200
        assert client.get("/health").status_code == 200
        ready = client.get("/ready").json()
        assert ready["status"] == "ready"
        assert ready["methods"][0]["method"] == "math_bm25"
        methods = {
            row["method"]: row for row in client.get("/models").json()["methods"]
        }
        assert methods["math_bm25"]["available"]
        assert methods["symbolic"]["available"]
        assert not methods["e5"]["available"]
        assert methods["math_bm25"]["default"]
        result = client.post(
            "/search",
            json={"text": "Solve the equation", "latex": "2x+3=11", "top_k": 3},
        )
        assert result.status_code == 200
        body = result.json()
        assert body["method"] == "math_bm25"
        assert "not a probability" in body["score_note"]
        assert len(body["results"]) == 3
        assert [row["rank"] for row in body["results"]] == [1, 2, 3]
        assert all(
            row["text"] and row["source"] and row["license"] == "CC0-1.0"
            for row in body["results"]
        )
        assert (
            client.post(
                "/search",
                json={"latex": "x^2-5x+6=0", "method": "symbolic", "top_k": 2},
            ).status_code
            == 200
        )
        assert client.get("/version").json()["models"]["math_bm25"]["index_version"]
        metrics = client.get("/metrics").json()
        assert metrics["search_requests"] == 2 and metrics["search_errors"] == 0


def test_api_missing_index_and_validation(settings):
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/search", json={"text": "Solve x=1"}).status_code == 503
        assert client.post("/search", json={"text": " "}).status_code == 422
        assert client.post("/search", json={"text": "x" * 2049}).status_code == 422
        assert client.post("/search", json={"latex": "x" * 513}).status_code == 422
        assert (
            client.post("/search", json={"text": "x=1", "top_k": 101}).status_code
            == 422
        )
        assert (
            client.post(
                "/search", json={"text": "x=1", "method": "../../etc/passwd"}
            ).status_code
            == 422
        )
        assert client.get("/metrics").json()["search_errors"] == 6


def test_search_timeout_does_not_expose_query_or_break_service(settings, capsys):
    build_index(settings, "math_bm25")
    settings.values["security"]["request_timeout_seconds"] = 0.01
    settings.values["security"]["max_inflight"] = 1
    with TestClient(create_app(settings)) as client:
        service = client.app.state.service
        original_search = service.search

        def slow_search(query, method, top_k):
            time.sleep(0.06)
            return original_search(query, method, top_k)

        service.search = slow_search
        response = client.post("/search", json={"text": "private query x=13"})
        assert response.status_code == 504
        assert "private query" not in response.text
        time.sleep(0.08)
        service.search = original_search
        assert client.post("/search", json={"text": "x=1"}).status_code == 200
        assert client.get("/metrics").json()["search_errors"] == 1
    assert "private query" not in capsys.readouterr().err
