# Kaggle quick backup procedure

Run this after each meaningful experiment or training stage.

## 1. Commit code first
Commit source, tests, schemas, and notebook changes to the current research branch in GitHub.

## 2. Create and verify a portable archive
From the notebook, after placing `backup_workspace.py` in the workspace:

```bash
!python /kaggle/working/neuro-core-n1/scripts/backup_workspace.py create \
  --root /kaggle/working \
  --output /kaggle/working/backup_exports \
  --label core-evolution
```

The script prints `BACKUP_VERIFIED` and the archive path only after checking ZIP CRCs, file sizes, and SHA-256 hashes.

## 3. Export from Kaggle
Use **Save Version** with notebook output enabled, then download the ZIP from the notebook's Output section. Upload that ZIP into Google Drive, in a folder such as `NEUROVERSE_BACKUPS`.

Do not delete the Kaggle output until the Drive upload is complete and verified.

## 4. Verify the Drive copy
Download the uploaded ZIP from Drive (or reopen it in Drive/Kaggle), then run:

```bash
!python /kaggle/working/neuro-core-n1/scripts/backup_workspace.py verify /path/to/downloaded/archive.zip
```

A successful result prints `BACKUP_VERIFIED` and `FILES_VERIFIED`.

## Important
The archive intentionally excludes common secret files and caches. Review the manifest before upload to ensure all required datasets/checkpoints are inside. Large model checkpoints must be included explicitly and verified. Never place API keys, OAuth tokens, or service-account credentials in the archive.
