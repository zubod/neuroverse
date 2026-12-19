#!/usr/bin/env python3
"""Measure a model package on disk and enforce the N1 200 MB limit."""
import argparse
import json
from pathlib import Path

LIMIT = 200_000_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", help="Exported model package directory")
    parser.add_argument("--limit-bytes", type=int, default=LIMIT)
    args = parser.parse_args()
    root = Path(args.directory)
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    files = sorted(p for p in root.rglob("*") if p.is_file())
    rows = [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size} for p in files]
    total = sum(row["bytes"] for row in rows)
    report = {
        "directory": str(root),
        "file_count": len(rows),
        "total_bytes": total,
        "limit_bytes": args.limit_bytes,
        "fits": total <= args.limit_bytes,
        "files": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if total > args.limit_bytes:
        raise SystemExit(f"N1 package exceeds limit by {total - args.limit_bytes} bytes")


if __name__ == "__main__":
    main()
