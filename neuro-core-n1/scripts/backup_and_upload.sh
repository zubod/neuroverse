#!/usr/bin/env bash
# One-command verified backup + Google Drive upload for Kaggle.
set -Eeuo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash backup_and_upload.sh WORKSPACE_DIR OUTPUT_DIR [LABEL]" >&2
  exit 2
fi
ROOT="$1"
OUT="$2"
LABEL="${3:-kaggle}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
mkdir -p "$OUT"
CREATE_OUTPUT="$("$PYTHON_BIN" "$SCRIPT_DIR/backup_workspace.py" create --root "$ROOT" --output "$OUT" --label "$LABEL")"
printf '%s\n' "$CREATE_OUTPUT"
ARCHIVE="$(printf '%s\n' "$CREATE_OUTPUT" | sed -n 's/^BACKUP_PATH: //p' | tail -n 1)"
if [[ -z "$ARCHIVE" || ! -f "$ARCHIVE" ]]; then
  echo "BACKUP_FAILED: archive path not found" >&2
  exit 1
fi
"$PYTHON_BIN" "$SCRIPT_DIR/upload_to_google_drive.py" "$ARCHIVE"
echo "BACKUP_AND_DRIVE_UPLOAD_CONFIRMED"
