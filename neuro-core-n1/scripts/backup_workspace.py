#!/usr/bin/env python3
"""Create and verify portable, checksum-manifested NEURO CORE workspace backups."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile
from datetime import datetime, timezone

DEFAULT_EXCLUDES = {
    ".git", "__pycache__", ".ipynb_checkpoints", ".cache",
    "node_modules", ".venv", "venv", "site-packages",
}
SECRET_MARKERS = (
    ".env", "credentials.json", "token.json", "token.pickle",
    "service-account", "private_key", "id_rsa", ".pem", ".p12",
)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def should_skip(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in DEFAULT_EXCLUDES for part in rel.parts):
        return True
    lower = path.name.lower()
    if any(marker in lower for marker in SECRET_MARKERS):
        return True
    if path.is_symlink():
        return True
    return False

def create_backup(root: Path, output_dir: Path, label: str) -> Path:
    root = root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    archive = output_dir / f"NEURO_CORE_{safe_label}_{stamp}.zip"
    files = sorted(p for p in root.rglob("*") if p.is_file() and not should_skip(p, root)
                   and output_dir.resolve() not in p.resolve().parents)
    manifest = {
        "format": "neuro-core-backup.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root_label": str(root.name),
        "files": [],
    }
    for p in files:
        manifest["files"].append({
            "path": p.relative_to(root).as_posix(),
            "size": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(root).as_posix())
        z.writestr("BACKUP_MANIFEST.json", manifest_bytes)
    verify_backup(archive)
    return archive

def verify_backup(archive: Path) -> None:
    with zipfile.ZipFile(archive, "r") as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC failure: {bad}")
        try:
            manifest = json.loads(z.read("BACKUP_MANIFEST.json"))
        except Exception as exc:
            raise RuntimeError(f"Manifest missing or invalid: {exc}") from exc
        names = set(z.namelist())
        for item in manifest.get("files", []):
            name = item["path"]
            if name not in names:
                raise RuntimeError(f"Missing file: {name}")
            data = z.read(name)
            digest = hashlib.sha256(data).hexdigest()
            if len(data) != item["size"] or digest != item["sha256"]:
                raise RuntimeError(f"Checksum/size mismatch: {name}")
    print(f"BACKUP_VERIFIED: {archive}")
    print(f"FILES_VERIFIED: {len(manifest.get('files', []))}")

def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("create")
    c.add_argument("--root", required=True, type=Path)
    c.add_argument("--output", required=True, type=Path)
    c.add_argument("--label", default="research")
    v = sub.add_parser("verify")
    v.add_argument("archive", type=Path)
    args = ap.parse_args()
    if args.command == "create":
        result = create_backup(args.root, args.output, args.label)
        print(f"BACKUP_PATH: {result}")
    else:
        verify_backup(args.archive)
    return 0

if __name__ == "__main__":
    sys.exit(main())
