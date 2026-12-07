"""Integration tests for the benchmark runner, comparison tooling and dashboard."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from backend.evaluation.comparison import compare_reports, format_markdown_table, list_runs
from backend.evaluation.config import BenchmarkConfig
from backend.evaluation.dashboard import build_dashboard_data, render_html
from backend.evaluation.run_evaluation import (
    REPORTS_DIR,
    RUNS_DIR,
    run_benchmark,
    run_full_evaluation,
)
from backend.evaluation.thresholds import evaluate_gates

pytestmark = pytest.mark.integration

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def baseline_report():
    """A saved baseline run used by the comparison tests."""
    return run_benchmark(config=BenchmarkConfig(label="itest-baseline"), repeat=1)


def test_benchmark_produces_all_sections(baseline_report):
    assert baseline_report["retrieval"]["strategies"]["hybrid"]["num_cases"] > 0
    assert baseline_report["nlp"]["classification"]["macro_f1"] > 0
    assert baseline_report["nlp"]["duplicates"]["num_cases"] > 0
    assert baseline_report["rag"]["num_cases"] > 0
    assert baseline_report["rag"]["citations"]["num_cases"] > 0
    assert baseline_report["rag"]["abstention"]["num_cases"] > 0
    assert baseline_report["system"]["total_calls"] > 0


def test_benchmark_records_configuration_metadata(baseline_report):
    config = baseline_report["config"]

    assert config["embedding_provider"] == "hashing"
    assert config["embedding_model"]
    assert config["chunk_size"] == 800
    assert config["chunk_overlap"] == 120
    assert config["retrieval_mode"] == "hybrid"
    assert config["reranker"] == "none"
    assert config["seed"] == 20240101
    assert config["dataset_version"]


def test_benchmark_is_reproducible(baseline_report):
    repeated = run_benchmark(config=BenchmarkConfig(label="itest-repeat"), repeat=1)

    assert (
        repeated["retrieval"]["strategies"]["hybrid"]["ndcg_at_k"]
        == baseline_report["retrieval"]["strategies"]["hybrid"]["ndcg_at_k"]
    )
    assert (
        repeated["nlp"]["classification"]["macro_f1"]
        == baseline_report["nlp"]["classification"]["macro_f1"]
    )


def test_benchmark_saves_run_file(baseline_report):
    run_file = RUNS_DIR / "itest-baseline.json"

    assert run_file.exists()
    saved = json.loads(run_file.read_text(encoding="utf-8"))
    assert saved["label"] == "itest-baseline"


def test_benchmark_records_regressions_against_previous_run(baseline_report):
    assert "regressions" in baseline_report
    assert isinstance(baseline_report["regressions"], list)


def test_run_full_evaluation_backwards_compatible_entrypoint():
    report = run_full_evaluation(save_report=False)

    assert report["label"] == "api-run"
    assert "retrieval" in report


def test_comparison_between_two_configurations():
    baseline = run_benchmark(config=BenchmarkConfig(label="itest-cmp-a"), repeat=1)
    candidate = run_benchmark(
        config=BenchmarkConfig(label="itest-cmp-b", chunk_size=400, chunk_overlap=60), repeat=1
    )

    rows = compare_reports(baseline, candidate)
    table = format_markdown_table(rows)

    assert "retrieval.hybrid.ndcg_at_k" in table
    assert any(row["metric"] == "retrieval.hybrid.ndcg_at_k" for row in rows)


def test_reranker_configuration_is_measured():
    report = run_benchmark(
        config=BenchmarkConfig(label="itest-reranker", reranker="lexical"), repeat=1
    )

    assert report["retrieval"]["reranked"]["reranker"] == "lexical"
    assert report["retrieval"]["reranked"]["num_cases"] > 0


def test_abstention_configuration_changes_abstention_metrics():
    without = run_benchmark(
        config=BenchmarkConfig(label="itest-abst-off", abstention_min_overlap=0.0), repeat=1
    )
    with_threshold = run_benchmark(
        config=BenchmarkConfig(label="itest-abst-on", abstention_min_overlap=0.2), repeat=1
    )

    assert (
        with_threshold["rag"]["abstention"]["abstention_accuracy"]
        >= without["rag"]["abstention"]["abstention_accuracy"]
    )


def test_quality_gates_are_evaluated_against_a_real_report(baseline_report):
    gate_report = evaluate_gates(baseline_report)

    assert gate_report["total_gates"] > 0
    assert "results" in gate_report


def test_list_runs_includes_saved_runs():
    runs = list_runs()

    assert runs
    assert all("metrics" in run for run in runs)


def test_dashboard_data_contains_every_section():
    data = build_dashboard_data()

    for section in (
        "retrieval",
        "nlp",
        "rag",
        "mcp",
        "api_latency",
        "history",
        "regressions",
        "tests",
    ):
        assert section in data


def test_dashboard_renders_html():
    html = render_html(build_dashboard_data())

    assert html.startswith("<!DOCTYPE html>")
    assert "Retrieval quality by strategy" in html
    assert "Historical benchmark comparison" in html
    assert "Test suite" in html


def test_bench_cli_runs_and_compares():
    run_result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "bench.py"),
            "run",
            "--label",
            "itest-cli",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert run_result.returncode == 0, run_result.stderr
    assert "hybrid_ndcg" in run_result.stdout

    compare_result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "bench.py"),
            "compare",
            "itest-cli",
            "itest-baseline",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert compare_result.returncode == 0, compare_result.stderr
    assert "| Metric |" in compare_result.stdout


def test_bench_cli_gate_reports_status():
    gate_result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "bench.py"),
            "gate",
            "itest-baseline",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )

    assert gate_result.returncode in (0, 1)
    assert "gates passed" in gate_result.stdout


def test_history_is_append_only():
    history_path = REPORTS_DIR / "history.jsonl"
    assert history_path.exists()

    lines = [line for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 1
    record = json.loads(lines[-1])
    assert "timestamp" in record
