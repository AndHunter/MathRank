"""Local HTTP load test using a fresh index build and a second warm start."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import Event, Thread

import httpx
import numpy as np
import psutil
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.serving.config import PUBLIC_METHODS, load_settings  # noqa: E402
from src.serving.indexing import build_index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUERIES = (
    "Solve $2x+3=11$ for $x$.",
    "Find the area of a rectangle with sides 6 and 9.",
    "Determine whether 97 is prime.",
    "Simplify $\\frac{x^2-9}{x-3}$ for $x\\ne3$.",
    "Compute the probability of an even result on a fair die.",
    "Find the greatest common divisor of 84 and 126.",
    "Factor $x^2+7x+12$.",
    "How many unordered pairs can be chosen from five people?",
)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def image_size(tag: str) -> int | None:
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Size}}", tag],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


async def wait_ready(
    url: str, process: subprocess.Popen, timeout: float = 120
) -> float:
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=1) as client:
        while time.perf_counter() - started < timeout:
            if process.poll() is not None:
                raise RuntimeError(f"Service exited with code {process.returncode}")
            try:
                response = await client.get(url + "/ready")
                if response.status_code == 200:
                    return time.perf_counter() - started
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.05)
    raise TimeoutError("Service did not become ready")


class MemorySampler:
    def __init__(self, process: subprocess.Popen):
        self.process = psutil.Process(process.pid)
        self.stop_event = Event()
        self.peak = 0
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.wait(0.02):
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                break

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop_event.set()
        self.thread.join(timeout=1)


def start_server(
    config: Path, port: int, log_path: Path
) -> tuple[subprocess.Popen, object]:
    stream = log_path.open("a", encoding="utf-8")
    env = os.environ.copy()
    env["MATHRANK_CONFIG"] = str(config)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-access-log",
            "--workers",
            "1",
        ],
        cwd=ROOT,
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
    )
    return process, stream


def stop_server(process: subprocess.Popen, stream: object) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    stream.close()


async def one_batch(url: str, method: str, count: int, concurrency: int) -> dict:
    slots = asyncio.Semaphore(concurrency)
    durations = []
    statuses = []
    async with httpx.AsyncClient(
        timeout=30, limits=httpx.Limits(max_connections=concurrency)
    ) as client:

        async def call(i: int):
            async with slots:
                started = time.perf_counter_ns()
                try:
                    response = await client.post(
                        url + "/search",
                        json={
                            "text": QUERIES[i % len(QUERIES)],
                            "method": method,
                            "top_k": 5,
                        },
                    )
                    statuses.append(response.status_code)
                except httpx.HTTPError:
                    statuses.append(0)
                durations.append((time.perf_counter_ns() - started) / 1e6)

        start = time.perf_counter()
        await asyncio.gather(*(call(i) for i in range(count)))
        wall = time.perf_counter() - start
    return {
        "requests": count,
        "successes": statuses.count(200),
        "errors": count - statuses.count(200),
        "p50_ms": float(np.percentile(durations, 50)),
        "p95_ms": float(np.percentile(durations, 95)),
        "throughput_qps": count / wall,
    }


async def run(args) -> list[dict]:
    original = load_settings(args.config)
    values = original.values.copy()
    values["index"] = original.values["index"].copy()
    values["methods"] = {
        name: item.copy() for name, item in original.values["methods"].items()
    }
    if args.enable_experimental:
        values["methods"]["e5"]["enabled"] = True
        values["methods"]["hybrid"]["enabled"] = True
    with tempfile.TemporaryDirectory(prefix="mathrank-load-") as temp:
        folder = Path(temp)
        values["index"]["root"] = str(folder / "indices")
        config_path = folder / "production.yaml"
        config_path.write_text(
            yaml.safe_dump(values, allow_unicode=True), encoding="utf-8"
        )
        settings = load_settings(config_path)
        enabled = [
            name for name in PUBLIC_METHODS if values["methods"][name]["enabled"]
        ]
        start = time.perf_counter()
        build_manifests = {name: build_index(settings, name) for name in enabled}
        cold_build_s = time.perf_counter() - start
        start = time.perf_counter()
        for name in enabled:
            build_index(settings, name)
        cache_reuse_s = time.perf_counter() - start
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        log_path = folder / "server.jsonl"
        first, first_stream = start_server(config_path, port, log_path)
        try:
            cold_boot_s = await wait_ready(url, first)
        finally:
            stop_server(first, first_stream)
        second, second_stream = start_server(config_path, port, log_path)
        try:
            with MemorySampler(second) as memory:
                warm_boot_s = await wait_ready(url, second)
                async with httpx.AsyncClient() as client:
                    available = {
                        row["method"]
                        for row in (await client.get(url + "/models")).json()["methods"]
                        if row["available"]
                    }
                docker_bytes = image_size(args.image_tag)
                rows = []
                for method in enabled:
                    if method not in available:
                        raise RuntimeError(f"Enabled model failed to load: {method}")
                    for concurrency in args.concurrency:
                        result = await one_batch(
                            url, method, args.requests, concurrency
                        )
                        rows.append(
                            {
                                "method": method,
                                "concurrency": concurrency,
                                **result,
                                "cold_index_build_s": cold_build_s,
                                "index_cache_reuse_s": cache_reuse_s,
                                "cold_start_s": cold_build_s + cold_boot_s,
                                "warm_start_s": warm_boot_s,
                                "index_build_s": build_manifests[method][
                                    "build_seconds"
                                ],
                                "index_version": build_manifests[method]["version"],
                                "peak_ram_mb": 0.0,
                                "docker_image_bytes": docker_bytes,
                            }
                        )
                for row in rows:
                    row["peak_ram_mb"] = memory.peak / 2**20
        finally:
            stop_server(second, second_stream)
        output = Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(
            json.dumps(
                {
                    "output": str(output),
                    "rows": len(rows),
                    "cold_build_s": cold_build_s,
                    "cold_boot_s": cold_boot_s,
                    "warm_boot_s": warm_boot_s,
                    "peak_ram_mb": memory.peak / 2**20,
                    "image_bytes": rows[0]["docker_image_bytes"],
                }
            )
        )
        return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--requests", type=int, default=80)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--output", default="reports/load_test_results.csv")
    parser.add_argument("--image-tag", default="mathrank:stage10")
    parser.add_argument("--enable-experimental", action="store_true")
    args = parser.parse_args()
    if args.requests < 1 or any(n < 1 for n in args.concurrency):
        parser.error("requests and concurrency must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = "0"
        raise SystemExit(subprocess.call([sys.executable, *sys.argv], env=environment))
    main()
