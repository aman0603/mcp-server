"""System & MCP tool reliability, latency (p50/p95/p99), and edge-case evaluator."""

from __future__ import annotations

import resource
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ToolCallScenario:
    """A single tool or service invocation scenario to benchmark."""

    name: str
    fn: Callable[[], Any]
    expect_error: bool = False


@dataclass
class SystemBenchmarkReport:
    """Latency, reliability, throughput, and memory metrics."""

    total_calls: int
    successful_calls: int
    error_count: int
    timeout_count: int
    tool_success_rate: float
    error_rate: float
    timeout_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    throughput_rps: float
    peak_memory_mb: float
    edge_cases_passed: int
    edge_cases_total: int
    failures: list[str] = field(default_factory=list)


def evaluate_system_performance(
    scenarios: list[ToolCallScenario],
    timeout_ms: float = 1500.0,
) -> SystemBenchmarkReport:
    """Execute scenarios, record p50/p95/p99 latency, success rate, and edge-case handling."""
    if not scenarios:
        return SystemBenchmarkReport(
            total_calls=0,
            successful_calls=0,
            error_count=0,
            timeout_count=0,
            tool_success_rate=1.0,
            error_rate=0.0,
            timeout_rate=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            p99_latency_ms=0.0,
            throughput_rps=0.0,
            peak_memory_mb=0.0,
            edge_cases_passed=0,
            edge_cases_total=0,
        )

    latencies_ms: list[float] = []
    successful = 0
    errors = 0
    timeouts = 0
    edge_total = 0
    edge_passed = 0
    failures: list[str] = []

    wall_start = time.perf_counter()
    for sc in scenarios:
        if sc.expect_error:
            edge_total += 1
        t0 = time.perf_counter()
        try:
            sc.fn()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            if elapsed_ms > timeout_ms:
                timeouts += 1
            if sc.expect_error:
                failures.append(f"{sc.name}: expected error but succeeded")
            else:
                successful += 1
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            if sc.expect_error:
                edge_passed += 1
                successful += 1
            else:
                errors += 1
                failures.append(f"{sc.name}: {exc}")
    wall_elapsed_s = max(1e-6, time.perf_counter() - wall_start)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    total = len(scenarios)
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return SystemBenchmarkReport(
        total_calls=total,
        successful_calls=successful,
        error_count=errors,
        timeout_count=timeouts,
        tool_success_rate=round(successful / total, 4),
        error_rate=round(errors / total, 4),
        timeout_rate=round(timeouts / total, 4),
        p50_latency_ms=round(float(np.percentile(arr, 50)), 2),
        p95_latency_ms=round(float(np.percentile(arr, 95)), 2),
        p99_latency_ms=round(float(np.percentile(arr, 99)), 2),
        throughput_rps=round(total / wall_elapsed_s, 2),
        peak_memory_mb=round(peak_kb / 1024.0, 2),
        edge_cases_passed=edge_passed,
        edge_cases_total=edge_total,
        failures=failures,
    )
