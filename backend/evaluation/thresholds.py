"""Quality gates: minimum acceptable metric thresholds for a benchmark run.

Thresholds live in ``thresholds.json`` next to this module so they can be
tuned without touching code. They describe the quality bar the system must
meet; the measured values always come from an actual benchmark run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

THRESHOLDS_PATH = Path(__file__).resolve().parent / "thresholds.json"


def load_thresholds() -> dict[str, Any]:
    """Load the configured quality gates."""
    if not THRESHOLDS_PATH.exists():
        return {"version": "unversioned", "gates": []}
    return json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))


def _get(report: dict[str, Any], path: list[str]) -> float | None:
    current: Any = report
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        return None
    return float(current)


def evaluate_gates(report: dict[str, Any]) -> dict[str, Any]:
    """Check a benchmark report against the configured quality gates."""
    thresholds = load_thresholds()
    results: list[dict[str, Any]] = []

    for gate in thresholds.get("gates", []):
        path = gate["path"]
        bound = float(gate["value"])
        direction = gate.get("direction", "gte")
        measured = _get(report, path)
        if measured is None:
            results.append(
                {
                    "metric": gate.get("metric", ".".join(path)),
                    "measured": None,
                    "threshold": bound,
                    "direction": direction,
                    "passed": False,
                    "reason": "metric missing from report",
                }
            )
            continue
        passed = measured >= bound if direction == "gte" else measured <= bound
        results.append(
            {
                "metric": gate.get("metric", ".".join(path)),
                "measured": measured,
                "threshold": bound,
                "direction": direction,
                "passed": bool(passed),
                "reason": "" if passed else "quality gate not met",
            }
        )

    failed = [r for r in results if not r["passed"]]
    return {
        "thresholds_version": thresholds.get("version", "unversioned"),
        "total_gates": len(results),
        "passed_gates": len(results) - len(failed),
        "failed_gates": len(failed),
        "all_passed": not failed,
        "results": results,
    }


def format_gate_report(gate_report: dict[str, Any]) -> str:
    """Render the gate evaluation as a markdown table."""
    lines = [
        "| Metric | Measured | Threshold | Direction | Result |",
        "|---|---|---|---|---|",
    ]
    for result in gate_report["results"]:
        measured = "n/a" if result["measured"] is None else f"{result['measured']:.4f}"
        status = "PASS" if result["passed"] else "FAIL"
        lines.append(
            f"| {result['metric']} | {measured} | {result['threshold']:.4f} | "
            f"{result['direction']} | {status} |"
        )
    return "\n".join(lines)
