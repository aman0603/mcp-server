#!/usr/bin/env python
"""Build the evaluation dashboard from the latest benchmark and test results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.evaluation.dashboard import build_dashboard_data, write_dashboard  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the evaluation dashboard")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "results" / "dashboard.html"))
    parser.add_argument("--json-output", default=str(PROJECT_ROOT / "results" / "dashboard.json"))
    args = parser.parse_args(argv)

    data = build_dashboard_data()
    output_path = write_dashboard(Path(args.output))
    json_path = Path(args.json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"Dashboard written to {output_path}")
    print(f"Dashboard data written to {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
