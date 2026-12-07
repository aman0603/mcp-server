#!/usr/bin/env python
"""Run the test suite and store a machine readable summary for the dashboard.

    python scripts/run_tests.py --suite all
    python scripts/run_tests.py --suite unit
    python scripts/run_tests.py --suite unit --suite integration
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "backend" / "evaluation" / "reports"
JUNIT_PATH = REPORTS_DIR / "pytest_junit.xml"
SUMMARY_PATH = REPORTS_DIR / "pytest_report.json"

SUITES = {
    "unit": ["-m", "unit"],
    "integration": ["-m", "integration"],
    "e2e": ["-m", "e2e"],
    "mcp": ["-m", "mcp"],
    "security": ["-m", "security"],
    "perf": ["-m", "perf"],
    "llm": ["-m", "llm"],
    "all": [],
}


def _parse_junit(path: Path) -> dict:
    if not path.exists():
        return {"available": False, "summary": {}, "failures": [], "categories": {}}

    tree = ET.parse(path)
    root = tree.getroot()
    suites = root.findall("testsuite") if root.tag == "testsuites" else [root]

    summary = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "time_seconds": 0.0,
    }
    failures: list[dict[str, str]] = []
    categories: dict[str, dict[str, int]] = {}

    for suite in suites:
        summary["total"] += int(suite.get("tests", 0))
        summary["failed"] += int(suite.get("failures", 0))
        summary["errors"] += int(suite.get("errors", 0))
        summary["skipped"] += int(suite.get("skipped", 0))
        summary["time_seconds"] += float(suite.get("time", 0.0))

        for case in suite.findall("testcase"):
            category = case.get("classname", "unknown").split(".")[0]
            bucket = categories.setdefault(category, {"total": 0, "failed": 0, "skipped": 0})
            bucket["total"] += 1
            failure = case.find("failure")
            error = case.find("error")
            skip = case.find("skipped")
            if failure is not None:
                bucket["failed"] += 1
                failures.append(
                    {
                        "nodeid": f"{case.get('classname')}::{case.get('name')}",
                        "outcome": "failed",
                        "message": (failure.get("message") or "")[:1000],
                    }
                )
            elif error is not None:
                bucket["failed"] += 1
                failures.append(
                    {
                        "nodeid": f"{case.get('classname')}::{case.get('name')}",
                        "outcome": "error",
                        "message": (error.get("message") or "")[:1000],
                    }
                )
            elif skip is not None:
                bucket["skipped"] += 1
                failures.append(
                    {
                        "nodeid": f"{case.get('classname')}::{case.get('name')}",
                        "outcome": "skipped",
                        "message": (skip.get("message") or "")[:500],
                    }
                )

    summary["passed"] = summary["total"] - summary["failed"] - summary["errors"] - summary["skipped"]
    return {"available": True, "summary": summary, "failures": failures, "categories": categories}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the test suite")
    parser.add_argument("--suite", action="append", choices=sorted(SUITES.keys()), default=None)
    parser.add_argument("--coverage", action="store_true", help="collect coverage")
    parser.add_argument("--extra", default="", help="extra pytest arguments")
    args = parser.parse_args(argv)

    suites = args.suite or ["all"]
    markers: list[str] = []
    for suite in suites:
        markers.extend(SUITES[suite])

    command = [str(PROJECT_ROOT / ".venv" / "bin" / "pytest"), "tests"]
    if markers:
        command.extend(markers)
    if args.coverage:
        command.extend(["--cov=backend", "--cov=mcp_server", "--cov-report=xml:results/coverage.xml"])
    if args.extra:
        command.extend(args.extra.split())
    command.extend(["--junitxml", str(JUNIT_PATH)])

    print("Running:", " ".join(command))
    started = time.time()
    completed = subprocess.run(command, cwd=PROJECT_ROOT)
    duration = time.time() - started

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = _parse_junit(JUNIT_PATH)
    summary["suites"] = suites
    summary["duration_seconds"] = round(duration, 2)
    summary["exit_code"] = completed.returncode
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary["summary"], indent=2))
    print(f"Summary written to {SUMMARY_PATH}")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
