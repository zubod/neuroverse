#!/usr/bin/env python3
"""Measure an exported N1 model package; optionally enforce a deployment budget."""
import argparse
import json
from pathlib import Path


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

    root = Path(args.directory)
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    files = sorted(p for p in root.rglob("*") if p.is_file())
    rows = [
        {"path": str(p.relative_to(root)), "bytes": p.stat().st_size}
        for p in files
    ]
    total = sum(row["bytes"] for row in rows)
    fits = None if args.limit_bytes is None else total <= args.limit_bytes
    report = {
        "directory": str(root),
        "file_count": len(rows),
        "total_bytes": total,
        "limit_bytes": args.limit_bytes,
        "fits": fits,
        "files": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if fits is False:
        raise SystemExit(
            f"N1 package exceeds configured budget by {total - args.limit_bytes} bytes"
        )


if __name__ == "__main__":
    main()
