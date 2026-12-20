#!/usr/bin/env python3
"""Upload verified NEURO CORE backups to Google Drive from Kaggle.

Credentials are read from Kaggle Secrets or environment variables. Never store
OAuth tokens in the repository or inside backup archives.
"""
from __future__ import annotations

import json
import mimetypes
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://www.googleapis.com/drive/v3"
UPLOAD = "https://www.googleapis.com/upload/drive/v3"
FOLDER_NAME = "NEUROVERSE_BACKUPS"
CHUNK = 8 * 1024 * 1024


def secret(name: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret(name)
    except Exception:
        value = None
    if not value:
        raise RuntimeError(f"Missing Kaggle Secret: {name}")
    return value


def request(url: str, method: str = "GET", data: bytes | None = None,
            headers: dict | None = None) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
        # 308 Resume Incomplete is the normal response for non-final
        # chunks in a Google Drive resumable upload.
        if exc.code == 308:
            return exc.code, dict(exc.headers), body
        raise RuntimeError(f"Google Drive HTTP {exc.code}: {body[:1000].decode('utf-8', 'replace')}") from exc


def access_token() -> str:
    payload = urllib.parse.urlencode({
        "client_id": secret("GOOGLE_CLIENT_ID"),
        "client_secret": secret("GOOGLE_CLIENT_SECRET"),
        "refresh_token": secret("GOOGLE_REFRESH_TOKEN"),
        "grant_type": "refresh_token",
    }).encode()
    _, _, raw = request("https://oauth2.googleapis.com/token", "POST", payload,
                        {"Content-Type": "application/x-www-form-urlencoded"})
    token = json.loads(raw).get("access_token")
    if not token:
        raise RuntimeError("OAuth refresh did not return an access token")
    return token


def json_api(url: str, token: str, method: str = "GET", body: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
        data = json.dumps(body).encode()
    _, _, raw = request(url, method, data, headers)
    return json.loads(raw) if raw else {}


def get_or_create_folder(token: str) -> str:
    q = urllib.parse.quote(f"name='{FOLDER_NAME}' and mimeType='application/vnd.google-apps.folder' and trashed=false")
    result = json_api(f"{API}/files?q={q}&fields=files(id,name)&pageSize=100", token)
    folders = result.get("files", [])
    if folders:
        return folders[0]["id"]
    folder = json_api(f"{API}/files?fields=id,name", token, "POST", {
        "name": FOLDER_NAME,
        "mimeType": "application/vnd.google-apps.folder",
    })
    if not folder.get("id"):
        raise RuntimeError("Google Drive folder creation returned no ID")
    return folder["id"]


def upload_resumable(path: Path, token: str, folder_id: str) -> dict:
    mime = mimetypes.guess_type(path.name)[0] or "application/zip"
    metadata = json.dumps({"name": path.name, "parents": [folder_id]}).encode()
    _, headers, _ = request(
        f"{UPLOAD}/files?uploadType=resumable&fields=id,name,size,md5Checksum",
        "POST", metadata,
        {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8",
         "X-Upload-Content-Type": mime, "X-Upload-Content-Length": str(path.stat().st_size)},
    )
    session_url = headers.get("Location") or headers.get("location")
    if not session_url:
        raise RuntimeError("Google Drive did not return a resumable upload URL")
    size = path.stat().st_size
    with path.open("rb") as stream:
        offset = 0
        while offset < size:
            chunk = stream.read(CHUNK)
            end = offset + len(chunk) - 1
            for attempt in range(5):
                try:
                    status, _, raw = request(session_url, "PUT", chunk, {
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{size}",
                    })
                    offset = end + 1
                    if status == 200 or status == 201:
                        result = json.loads(raw)
                        if int(result.get("size", -1)) != size:
                            raise RuntimeError("Uploaded file size does not match local archive")
                        return result
                    break
                except RuntimeError:
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)
    raise RuntimeError("Upload ended without a final Drive file record")


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: upload_to_google_drive.py /path/to/verified_backup.zip")
        return 2
    archive = Path(sys.argv[1]).resolve()
    if not archive.is_file() or archive.suffix.lower() != ".zip":
        raise RuntimeError("Input must be an existing ZIP backup")
    # Re-run the local manifest/CRC verification before any upload.
    from backup_workspace import verify_backup
    verify_backup(archive)
    token = access_token()
    folder_id = get_or_create_folder(token)
    result = upload_resumable(archive, token, folder_id)
    # Read-after-write verification against Drive metadata.
    remote = json_api(f"{API}/files/{result['id']}?fields=id,name,size,md5Checksum,parents,trashed", token)
    if remote.get("trashed") or int(remote.get("size", -1)) != archive.stat().st_size:
        raise RuntimeError("Drive read-after-write verification failed")
    if folder_id not in remote.get("parents", []):
        raise RuntimeError("Uploaded backup is not in the expected Drive folder")
    print("DRIVE_BACKUP_CONFIRMED")
    print(f"DRIVE_FILE_ID: {remote['id']}")
    print(f"DRIVE_FILE_NAME: {remote['name']}")
    print(f"DRIVE_FILE_SIZE: {remote['size']}")
    print(f"DRIVE_FOLDER: {FOLDER_NAME}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"DRIVE_BACKUP_FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
