"""Dataset manifest handling for reproducible evaluations.

The manifest records the version of every bundled dataset together with a
SHA-256 checksum. Loading a dataset verifies the checksum so a silently edited
dataset can never produce a misleading benchmark.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
MANIFEST_PATH = DATASETS_DIR / "manifest.json"


def sha256_of(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest() -> dict:
    """Load the dataset manifest."""
    if not MANIFEST_PATH.exists():
        return {"version": "unversioned", "datasets": {}}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def manifest_version() -> str:
    """Return the dataset version string."""
    return str(load_manifest().get("version", "unversioned"))


def verify_datasets(raise_on_mismatch: bool = True) -> list[dict[str, str]]:
    """Verify every dataset checksum listed in the manifest."""
    manifest = load_manifest()
    results: list[dict[str, str]] = []
    for filename, entry in (manifest.get("datasets") or {}).items():
        path = DATASETS_DIR / filename
        if not path.exists():
            results.append({"file": filename, "status": "missing", "expected": "", "actual": ""})
            continue
        actual = sha256_of(path)
        expected = str(entry.get("sha256", ""))
        status = "ok" if actual == expected else "checksum_mismatch"
        results.append(
            {"file": filename, "status": status, "expected": expected, "actual": actual}
        )
    if raise_on_mismatch:
        broken = [r for r in results if r["status"] != "ok"]
        if broken:
            details = ", ".join(f"{r['file']}:{r['status']}" for r in broken)
            raise RuntimeError(f"Evaluation dataset integrity check failed: {details}")
    return results


def write_manifest(version: str, descriptions: dict[str, str] | None = None) -> dict:
    """Regenerate the manifest from the files currently on disk."""
    manifest: dict[str, Any] = {
        "version": version,
        "datasets": {},
    }
    descriptions = descriptions or {}
    for path in sorted(DATASETS_DIR.glob("*.jsonl")):
        rows = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        manifest["datasets"][path.name] = {
            "sha256": sha256_of(path),
            "records": len(rows),
            "description": descriptions.get(path.name, ""),
        }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
