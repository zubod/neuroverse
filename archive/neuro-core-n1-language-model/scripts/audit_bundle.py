#!/usr/bin/env python3
"""Measure and validate an exported N1 model package before deployment."""
import argparse
import json
from pathlib import Path


REQUIRED_PACKAGE_FILES = {"config.json", "tokenizer.json"}
RECOGNIZED_WEIGHT_FILES = {"model.safetensors", "pytorch_model.bin"}


def reject_symlink_components(path, label):
    candidate = Path(path).absolute()
    cursor = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"{label} path contains a symlink: {cursor}")


def inventory_package(directory):
    root_input = Path(directory).absolute()
    reject_symlink_components(root_input, "Package root")
    root = root_input
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")

    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Package must not contain symlinks: {path.relative_to(root)}")
        if path.is_file():
            rows.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
            })

    # Transformers loads the model configuration and tokenizer from the package root.
    # Nested lookalikes must not satisfy the deployment contract.
    root_names = {row["path"] for row in rows if "/" not in row["path"]}
    missing = sorted(REQUIRED_PACKAGE_FILES - root_names)
    if missing:
        raise ValueError(f"Package is missing required config/tokenizer files: {missing}")
    if not (RECOGNIZED_WEIGHT_FILES & root_names):
        raise ValueError("Package is missing recognized model weights (model.safetensors or pytorch_model.bin)")
    if any(row["bytes"] <= 0 for row in rows):
        empty = [row["path"] for row in rows if row["bytes"] <= 0]
        raise ValueError(f"Package contains empty files: {empty}")

    total = sum(row["bytes"] for row in rows)
    weight_bytes = sum(row["bytes"] for row in rows if row["path"] in RECOGNIZED_WEIGHT_FILES)
    return {
        "directory": str(root),
        "file_count": len(rows),
        "total_bytes": total,
        "total_mib": round(total / (1024 ** 2), 3),
        "weight_bytes": weight_bytes,
        "weight_mib": round(weight_bytes / (1024 ** 2), 3),
        "required_files_present": True,
        "recognized_weights_present": True,
        "files": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", help="Exported model package directory")
    parser.add_argument(
        "--limit-bytes",
        type=int,
        default=None,
        help="Optional maximum package size in bytes; no fixed cap is imposed by default",
    )
    args = parser.parse_args()
    if args.limit_bytes is not None and args.limit_bytes < 1:
        parser.error("--limit-bytes must be a positive integer")

    try:
        report = inventory_package(args.directory)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    fits = None if args.limit_bytes is None else report["total_bytes"] <= args.limit_bytes
    report.update({"limit_bytes": args.limit_bytes, "fits": fits})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if fits is False:
        raise SystemExit(
            f"N1 package exceeds configured budget by {report['total_bytes'] - args.limit_bytes} bytes"
        )


if __name__ == "__main__":
    main()
