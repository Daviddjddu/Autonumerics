"""Content-hash utilities for the frozen input layer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

DEFAULT_EXCLUDED_TOP_LEVEL = {
    ".git",
    "blind_evaluator",
    "blind_evaluator_analysis",
    "blind_evaluator_outputs",
    "blind_evaluator_private",
    "blind_evaluator_comparison",
    "outputs",
    ".venv",
    "__pycache__",
    ".pytest_cache",
}
DEFAULT_EXCLUDED_FILES = {
    "blind_evaluator_audit.md",
    "frozen_artifacts_manifest.json",
}


def _is_macos_metadata(path: Path) -> bool:
    return path.name == ".DS_Store"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    root: Path,
    *,
    excluded_top_level: Iterable[str] = DEFAULT_EXCLUDED_TOP_LEVEL,
    excluded_files: Iterable[str] = DEFAULT_EXCLUDED_FILES,
) -> dict[str, Any]:
    root = root.resolve()
    excluded_top_level = set(excluded_top_level)
    excluded_files = set(excluded_files)
    files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] in excluded_top_level:
            continue
        if any(part in {"__pycache__", ".pytest_cache"} for part in relative.parts):
            continue
        if relative.as_posix() in excluded_files:
            continue
        # Finder metadata is not experiment content and changes merely by browsing
        # directories. It is explicitly excluded rather than silently tolerated.
        if _is_macos_metadata(relative):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        files.append(
            {
                "path": relative.as_posix(),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return {"manifest_version": 1, "file_count": len(files), "files": files}


def manifest_digest(manifest: dict[str, Any]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_manifest(root: Path, expected: dict[str, Any]) -> dict[str, Any]:
    actual = build_manifest(root)
    expected_by_path = {
        item["path"]: item
        for item in expected["files"]
        if not _is_macos_metadata(Path(item["path"]))
    }
    actual_by_path = {item["path"]: item for item in actual["files"]}
    added = sorted(set(actual_by_path).difference(expected_by_path))
    removed = sorted(set(expected_by_path).difference(actual_by_path))
    changed = sorted(
        path
        for path in set(actual_by_path).intersection(expected_by_path)
        if actual_by_path[path] != expected_by_path[path]
    )
    return {
        "ok": not added and not removed and not changed,
        "expected_file_count": expected["file_count"],
        "actual_file_count": actual["file_count"],
        "added": added,
        "removed": removed,
        "changed": changed,
        "ignored_metadata_policy": ".DS_Store is excluded from frozen experiment-content verification",
    }


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
