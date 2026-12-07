#!/usr/bin/env python
"""Headless load-test runner.

Starts the API server, seeds a small corpus, runs a Locust scenario and writes
a JSON report containing latency percentiles, throughput, error rate and the
CPU/memory usage observed during the run.

    python scripts/run_load_test.py --users 10 --spawn-rate 5 --duration 30s
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(host: str, port: int, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def _server_env(workspace: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "DATABASE_URL": f"sqlite:///{workspace / 'load.db'}",
            "QDRANT_LOCATION": ":memory:",
            "QDRANT_COLLECTION": "load_chunks",
            "EMBEDDING_PROVIDER": "hashing",
            "EMBEDDING_MODEL": "hashing-384",
            "EMBEDDING_DIMENSION": "384",
            "CHUNK_SIZE": "800",
            "CHUNK_OVERLAP": "120",
            "LLM_PROVIDER": "none",
            "PYTHONPATH": str(PROJECT_ROOT),
        }
    )
    return env


def _seed_corpus(base_url: str) -> None:
    import httpx

    documents = [
        (
            "load_retention.txt",
            "Corporate Data Retention Policy: Customer records must be retained for 7 years and "
            "PII is anonymized afterwards.",
        ),
        (
            "load_encryption.txt",
            "Encryption Standard: Customer personal data must be encrypted at rest using "
            "AES-256 and in transit with TLS 1.3.",
        ),
        (
            "load_deployment.txt",
            "Deployment Guide: The FastAPI backend and Qdrant database are deployed on "
            "Kubernetes with horizontal pod autoscaling.",
        ),
    ]
    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        for filename, content in documents:
            client.post(
                "/api/v1/documents/upload",
                files={"file": (filename, content.encode("utf-8"), "text/plain")},
                data={"author": "LoadTest", "category": "Technical & Engineering"},
            )


def _run_locust(
    host: str,
    users: int,
    spawn_rate: int,
    duration: str,
    csv_prefix: Path,
) -> None:
    command = [
        str(PROJECT_ROOT / ".venv" / "bin" / "locust"),
        "-f",
        str(PROJECT_ROOT / "tests" / "perf" / "locustfile.py"),
        "--host",
        host,
        "--headless",
        "-u",
        str(users),
        "-r",
        str(spawn_rate),
        "-t",
        duration,
        "--csv",
        str(csv_prefix),
        "--csv-full-history",
        "--only-summary",
    ]
    subprocess.run(command, check=False, cwd=PROJECT_ROOT)


def _read_locust_stats(csv_prefix: Path) -> dict[str, Any]:
    stats_path = csv_prefix.with_name(csv_prefix.name + "_stats.csv")
    failures_path = csv_prefix.with_name(csv_prefix.name + "_failures.csv")
    summary: dict[str, Any] = {"endpoints": []}

    if stats_path.exists():
        import csv

        with stats_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("Name") in (None, "", "Aggregated"):
                    continue
                summary["endpoints"].append(
                    {
                        "name": row["Name"],
                        "requests": int(row["Request Count"] or 0),
                        "failures": int(row["Failure Count"] or 0),
                        "median_ms": float(row["Median Response Time"] or 0),
                        "p95_ms": float(row["95%"] or 0),
                        "p99_ms": float(row["99%"] or 0),
                        "rps": float(row["Requests/s"] or 0),
                        "error_rate": (
                            float(row["Failure Count"] or 0) / float(row["Request Count"] or 1)
                        ),
                    }
                )

    if failures_path.exists():
        summary["failure_rows"] = failures_path.read_text(encoding="utf-8").splitlines()[1:]

    return summary


def _sample_process_resources(pid: int, stop_event, interval: float = 0.5) -> dict[str, Any]:
    import psutil

    samples: list[float] = []
    rss_samples: list[float] = []
    try:
        process = psutil.Process(pid)
        while not stop_event.is_set():
            try:
                samples.append(process.cpu_percent(interval=None))
                rss_samples.append(process.memory_info().rss / (1024 * 1024))
            except psutil.NoSuchProcess:
                break
            stop_event.wait(interval)
    except psutil.Error:
        pass

    return {
        "cpu_percent_peak": round(max(samples), 2) if samples else 0.0,
        "cpu_percent_mean": round(sum(samples) / len(samples), 2) if samples else 0.0,
        "memory_mb_peak": round(max(rss_samples), 2) if rss_samples else 0.0,
        "memory_mb_mean": round(sum(rss_samples) / len(rss_samples), 2) if rss_samples else 0.0,
        "samples": len(samples),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Locust load test headlessly")
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--spawn-rate", type=int, default=5)
    parser.add_argument("--duration", default="30s")
    parser.add_argument("--output", default=str(RESULTS_DIR / "load_test_report.json"))
    args = parser.parse_args(argv)

    import tempfile

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="eks-load-"))
    port = _free_port()
    host = f"http://127.0.0.1:{port}"

    server_log_path = RESULTS_DIR / "load_test_server.log"
    server_log = open(server_log_path, "w", encoding="utf-8")
    server = subprocess.Popen(
        [
            str(PROJECT_ROOT / ".venv" / "bin" / "python"),
            "-m",
            "uvicorn",
            "backend.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=_server_env(workspace),
        cwd=PROJECT_ROOT,
        stdout=server_log,
        stderr=subprocess.STDOUT,
    )

    csv_prefix = RESULTS_DIR / "load_test"
    report: dict[str, Any] = {
        "started_at": time.time(),
        "config": {
            "users": args.users,
            "spawn_rate": args.spawn_rate,
            "duration": args.duration,
            "host": host,
        },
    }

    try:
        if not _wait_for_server("127.0.0.1", port):
            raise RuntimeError("API server did not start in time")
        _seed_corpus(host)

        import threading

        resource_samples: dict[str, Any] = {}
        stop_event = threading.Event()

        def _monitor():
            resource_samples.update(_sample_process_resources(server.pid, stop_event))

        monitor = threading.Thread(target=_monitor, daemon=True)
        monitor.start()

        _run_locust(host, args.users, args.spawn_rate, args.duration, csv_prefix)
        stop_event.set()
        monitor.join(timeout=10)
        report["resources"] = resource_samples
        report["locust"] = _read_locust_stats(csv_prefix)
    finally:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        server_log.close()
        shutil.rmtree(workspace, ignore_errors=True)

    report["finished_at"] = time.time()
    report["duration_seconds"] = round(report["finished_at"] - report["started_at"], 2)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nLoad test report written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
