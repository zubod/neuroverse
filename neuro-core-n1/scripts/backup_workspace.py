#!/usr/bin/env python3
"""Create, verify, and safely restore portable NEURO CORE workspace backups."""
from __future__ import annotations
import argparse, hashlib, json, sys, zipfile
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
FORMAT="neuro-core-backup.v2"
EXCLUDES={".git","__pycache__",".ipynb_checkpoints",".cache","node_modules",".venv","venv","site-packages",".kaggle",".config"}
SECRET_NAMES={"kaggle.json","credentials.json","token.json","token.pickle","client_secret.json","oauth_credentials.json"}
SECRET_MARKERS=(".env","secret","credential","token","private_key","id_rsa","id_ed25519",".pem",".p12",".pfx",".key","cookie")
def digest(data): return hashlib.sha256(data).hexdigest()
def file_digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
def safe_member(name):
    p=PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and bool(p.parts)
def should_skip(path,root):
    rel=path.relative_to(root)
    if any(part.lower() in EXCLUDES for part in rel.parts): return True
    name=path.name.lower()
    return path.is_symlink() or name in SECRET_NAMES or any(x in name for x in SECRET_MARKERS)
def create_backup(root,output_dir,label):
    root=root.resolve(); output_dir=output_dir.resolve()
    if not root.is_dir(): raise ValueError(f"Workspace root is not a directory: {root}")
    output_dir.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    label="".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:64] or "snapshot"
    archive=output_dir/f"NEURO_CORE_{label}_{stamp}.zip"
    files=[]
    for p in root.rglob("*"):
        if not p.is_file() or should_skip(p,root): continue
        resolved=p.resolve()
        if resolved==output_dir or output_dir in resolved.parents: continue
        files.append(p)
    files.sort()
    manifest={"format":FORMAT,"created_utc":datetime.now(timezone.utc).isoformat(),"root_label":root.name,"file_count":len(files),"files":[]}
    for p in files: manifest["files"].append({"path":p.relative_to(root).as_posix(),"size":p.stat().st_size,"sha256":file_digest(p)})
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files: z.write(p,p.relative_to(root).as_posix())
        z.writestr("BACKUP_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    verify_backup(archive); return archive
def verify_backup(archive):
    with zipfile.ZipFile(archive,"r") as z:
        if z.testzip(): raise RuntimeError("ZIP CRC failure")
        names=z.namelist()
        if len(names)!=len(set(names)): raise RuntimeError("Duplicate archive paths")
        if any(not safe_member(n) for n in names): raise RuntimeError("Unsafe archive path")
        manifest=json.loads(z.read("BACKUP_MANIFEST.json"))
        if manifest.get("format")!=FORMAT: raise RuntimeError("Unsupported backup format")
        listed={x["path"] for x in manifest.get("files",[])}
        actual=set(names)-{"BACKUP_MANIFEST.json"}
        if listed!=actual: raise RuntimeError("Manifest and archive contents differ")
        for item in manifest["files"]:
            data=z.read(item["path"])
            if len(data)!=item["size"] or digest(data)!=item["sha256"]: raise RuntimeError(f"Checksum/size mismatch: {item['path']}")
    print(f"BACKUP_VERIFIED: {archive}"); print(f"FILES_VERIFIED: {len(manifest['files'])}"); return manifest
def restore_backup(archive,destination):
    manifest=verify_backup(archive); destination=destination.resolve(); destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,"r") as z:
        for item in manifest["files"]:
            name=item["path"]
            if not safe_member(name): raise RuntimeError(f"Unsafe restore path: {name}")
            target=(destination/Path(*PurePosixPath(name).parts)).resolve()
            if target!=destination and destination not in target.parents: raise RuntimeError(f"Restore escapes destination: {name}")
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,target.open("wb") as dst:
                while True:
                    chunk=src.read(1024*1024)
                    if not chunk: break
                    dst.write(chunk)
    print(f"RESTORE_VERIFIED: {destination}"); print(f"FILES_RESTORED: {len(manifest['files'])}")
def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest="command",required=True)
    c=sub.add_parser("create"); c.add_argument("--root",required=True,type=Path); c.add_argument("--output",required=True,type=Path); c.add_argument("--label",default="research")
    v=sub.add_parser("verify"); v.add_argument("archive",type=Path)
    r=sub.add_parser("restore"); r.add_argument("archive",type=Path); r.add_argument("--destination",required=True,type=Path)
    a=ap.parse_args()
    if a.command=="create":
        p=create_backup(a.root,a.output,a.label); print(f"BACKUP_PATH: {p}")
    elif a.command=="verify": verify_backup(a.archive)
    else: restore_backup(a.archive,a.destination)
    return 0
if __name__=="__main__": sys.exit(main())
