"""Notebook helper: call checkpoint(reason) after durable research milestones."""
from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))
from backup_workspace import create_backup,verify_backup
WORKSPACE=Path(os.environ.get("NEURO_BACKUP_ROOT","/kaggle/working"))
OUTPUT=Path(os.environ.get("NEURO_BACKUP_OUTPUT","/kaggle/working/backup_exports"))
def checkpoint(reason="milestone"):
    archive=create_backup(WORKSPACE,OUTPUT,reason)
    verify_backup(archive)
    print(f"IPHONE_EXPORT_READY: {archive}")
    return str(archive)
