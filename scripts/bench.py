#!/usr/bin/env python
"""Benchmark CLI: run, compare, sweep and gate retrieval/NLP/RAG measurements.

Examples
--------
    python scripts/bench.py run --label baseline
    python scripts/bench.py run --label chunk400 --chunk-size 400 --chunk-overlap 60
    python scripts/bench.py compare baseline chunk400
    python scripts/bench.py sweep --chunk-sizes 400,800,1200
    python scripts/bench.py gate baseline
    python scripts/bench.py history
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.evaluation.comparison import (  # noqa: E402
    compare_reports,
    format_markdown_table,
    history,
    list_runs,
    load_report,
)
from backend.evaluation.config import BenchmarkConfig  # noqa: E402
from backend.evaluation.run_evaluation import run_benchmark  # noqa: E402
from backend.evaluation.thresholds import evaluate_gates, format_gate_report  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Enterprise Knowledge Server benchmarks")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a single benchmark configuration")
    run.add_argument("--label", required=True)
    run.add_argument("--embedding-provider", default="hashing")
    run.add_argument("--embedding-model", default="hashing-384")
    run.add_argument("--embedding-dimension", type=int, default=384)
    run.add_argument("--chunk-size", type=int, default=800)
    run.add_argument("--chunk-overlap", type=int, default=120)
    run.add_argument("--retrieval-mode", default="hybrid", choices=["hybrid", "semantic", "keyword"])
    run.add_argument("--vector-weight", type=float, default=0.65)
    run.add_argument("--bm25-weight", type=float, default=0.35)
    run.add_argument("--rrf-k", type=int, default=60)
    run.add_argument("--reranker", default="none", choices=["none", "lexical", "embedding"])
    run.add_argument("--top-k", type=int, default=5)
    run.add_argument("--duplicate-threshold", type=float, default=0.92)
    run.add_argument("--abstention-min-overlap", type=float, default=0.0)
    run.add_argument("--seed", type=int, default=20240101)
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument("--datasets-dir", default=None, help="folder of .jsonl overrides (falls back to datasets/)")
    run.add_argument("--notes", default="")

    compare = sub.add_parser("compare", help="compare two saved runs")
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument("--json", action="store_true")

    sweep = sub.add_parser("sweep", help="run a sweep over one parameter")
    sweep.add_argument(
        "--parameter",
        default="chunk_size",
        choices=["chunk_size", "chunk_overlap", "duplicate_threshold", "vector_weight", "reranker", "abstention_min_overlap"],
    )
    sweep.add_argument("--values", required=True, help="comma separated values")
    sweep.add_argument("--label-prefix", default=None)
    sweep.add_argument("--repeat", type=int, default=1)

    gate = sub.add_parser("gate", help="check a run against quality thresholds")
    gate.add_argument("label")
    gate.add_argument("--json", action="store_true")

    sub.add_parser("history", help="print the benchmark history")
    sub.add_parser("runs", help="list saved benchmark runs")
    return parser


def _config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        label=args.label,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        embedding_dimension=args.embedding_dimension,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        retrieval_mode=args.retrieval_mode,
        vector_weight=args.vector_weight,
        bm25_weight=args.bm25_weight,
        rrf_k=args.rrf_k,
        reranker=args.reranker,
        top_k=args.top_k,
        duplicate_threshold=args.duplicate_threshold,
        abstention_min_overlap=args.abstention_min_overlap,
        seed=args.seed,
        datasets_dir=args.datasets_dir,
        notes=args.notes,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    report = run_benchmark(config=config, repeat=args.repeat)
    print(f"Run '{report['label']}' completed")
    print(
        json.dumps(
            {
                "retrieval_hybrid_ndcg": report["retrieval"]["strategies"]["hybrid"]["ndcg_at_k"],
                "reranked_ndcg": report["retrieval"]["reranked"]["ndcg_at_k"],
                "macro_f1": report["nlp"]["classification"]["macro_f1"],
                "duplicate_f1": report["nlp"]["duplicates"]["pair_f1"],
                "faithfulness": report["rag"]["faithfulness"],
                "citation_precision": report["rag"]["citations"]["citation_precision"],
                "abstention_accuracy": report["rag"]["abstention"]["abstention_accuracy"],
                "p95_latency_ms": report["system"]["p95_latency_ms"],
                "indexing_docs_per_min": report["system"]["indexing_throughput_docs_per_min"],
                "regressions": report.get("regressions", []),
            },
            indent=2,
        )
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = load_report(args.baseline)
    candidate = load_report(args.candidate)
    rows = compare_reports(baseline, candidate)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(format_markdown_table(rows))
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    values = [v.strip() for v in args.values.split(",") if v.strip()]
    prefix = args.label_prefix or f"sweep-{args.parameter}"
    base = BenchmarkConfig(label=prefix)
    reports = []
    for raw in values:
        if args.parameter == "reranker":
            value: object = raw
        else:
            value = float(raw)
        if args.parameter == "chunk_size":
            config = BenchmarkConfig(**{**base.__dict__, "label": f"{prefix}-{raw}", "chunk_size": int(value)})
        elif args.parameter == "chunk_overlap":
            config = BenchmarkConfig(**{**base.__dict__, "label": f"{prefix}-{raw}", "chunk_overlap": int(value)})
        elif args.parameter == "duplicate_threshold":
            config = BenchmarkConfig(
                **{**base.__dict__, "label": f"{prefix}-{raw}", "duplicate_threshold": float(value)}
            )
        elif args.parameter == "vector_weight":
            weight = float(value)
            config = BenchmarkConfig(
                **{
                    **base.__dict__,
                    "label": f"{prefix}-{raw}",
                    "vector_weight": weight,
                    "bm25_weight": round(1.0 - weight, 4),
                }
            )
        elif args.parameter == "abstention_min_overlap":
            config = BenchmarkConfig(
                **{**base.__dict__, "label": f"{prefix}-{raw}", "abstention_min_overlap": float(value)}
            )
        else:
            config = BenchmarkConfig(**{**base.__dict__, "label": f"{prefix}-{raw}", "reranker": str(value)})
        report = run_benchmark(config=config, repeat=args.repeat)
        reports.append(report)

    rows = []
    for report in reports:
        rows.append(
            {
                "label": report["label"],
                "hybrid_ndcg": report["retrieval"]["strategies"]["hybrid"]["ndcg_at_k"],
                "hybrid_mrr": report["retrieval"]["strategies"]["hybrid"]["mrr"],
                "reranked_ndcg": report["retrieval"]["reranked"]["ndcg_at_k"],
                "macro_f1": report["nlp"]["classification"]["macro_f1"],
                "duplicate_f1": report["nlp"]["duplicates"]["pair_f1"],
                "faithfulness": report["rag"]["faithfulness"],
                "abstention_accuracy": report["rag"]["abstention"]["abstention_accuracy"],
                "p95_latency_ms": report["system"]["p95_latency_ms"],
            }
        )
    print(json.dumps(rows, indent=2))
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    report = load_report(args.label)
    gate_report = evaluate_gates(report)
    if args.json:
        print(json.dumps(gate_report, indent=2))
    else:
        print(format_gate_report(gate_report))
        print(
            f"\n{gate_report['passed_gates']}/{gate_report['total_gates']} gates passed"
        )
    return 0 if gate_report["all_passed"] else 1


def _cmd_history(_args: argparse.Namespace) -> int:
    rows = history()
    print(json.dumps(rows, indent=2))
    return 0


def _cmd_runs(_args: argparse.Namespace) -> int:
    runs: list[dict] = list_runs()
    print(json.dumps(runs, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "run": _cmd_run,
        "compare": _cmd_compare,
        "sweep": _cmd_sweep,
        "gate": _cmd_gate,
        "history": _cmd_history,
        "runs": _cmd_runs,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
