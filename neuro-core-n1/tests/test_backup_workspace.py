import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from backup_workspace import create_backup, restore_backup, verify_backup

class BackupWorkspaceTests(unittest.TestCase):
    def test_create_verify_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); root=base/"workspace"; out=base/"out"; restored=base/"restored"
            (root/"data").mkdir(parents=True)
            (root/"data"/"sample.txt").write_text("neuro-core",encoding="utf-8")
            (root/"kaggle.json").write_text('{"key":"must-not-be-backed-up"}',encoding="utf-8")
            (root/".kaggle").mkdir()
            (root/".kaggle"/"secret").write_text("excluded",encoding="utf-8")
            archive=create_backup(root,out,"unit-test")
            manifest=verify_backup(archive)
            self.assertEqual(manifest["file_count"],1)
            restore_backup(archive,restored)
            self.assertEqual((restored/"data"/"sample.txt").read_text(encoding="utf-8"),"neuro-core")
            self.assertFalse((restored/"kaggle.json").exists())
            self.assertFalse((restored/".kaggle").exists())

    def test_detects_tampered_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); root=base/"workspace"; out=base/"out"
            root.mkdir(); (root/"a.txt").write_text("original",encoding="utf-8")
            archive=create_backup(root,out,"tamper")
            with zipfile.ZipFile(archive,"r") as src:
                entries={n:src.read(n) for n in src.namelist()}
            entries["a.txt"]=b"tampered"
            broken=out/"broken.zip"
            with zipfile.ZipFile(broken,"w") as dst:
                for name,data in entries.items(): dst.writestr(name,data)
            with self.assertRaises(RuntimeError):
                verify_backup(broken)

if __name__=="__main__":
    unittest.main()
