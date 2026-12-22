# NEURO CORE backups to iPhone (without Google Drive)

## What this provides
- GitHub research branch remains the versioned source for code, tests, schemas, and documentation.
- Kaggle creates timestamped ZIP snapshots for datasets, notebooks, checkpoints, logs, and reports.
- Every ZIP contains a SHA-256 manifest and is verified before it is considered ready.
- The archive is exposed in Kaggle notebook Output so it can be downloaded to the iPhone and saved in the Files app.
- No Google OAuth, Drive API, API keys, or manual secret setup is required.

## One-time Kaggle setup
1. Add the scripts from neuro-core-n1/scripts to the Kaggle working directory (or clone the feature/core-evolution branch).
2. In a notebook cell, add:
       import sys
       sys.path.insert(0, "/kaggle/working/neuro-core-n1/scripts")
       from backup_hook import checkpoint
3. Call checkpoint("after-data-validation") after data validation, checkpoint("after-training") after each training/checkpoint save, and checkpoint("after-evaluation") after evaluation/report creation.
4. Use Kaggle Save Version with notebook output enabled. The ZIP appears in the notebook's Output panel.

## Restore test
Verify a downloaded ZIP in a fresh Kaggle session:
       python /kaggle/working/neuro-core-n1/scripts/backup_workspace.py verify /path/to/NEURO_CORE_....zip
Restore into a separate clean folder:
       python /kaggle/working/neuro-core-n1/scripts/backup_workspace.py restore /path/to/NEURO_CORE_....zip --destination /kaggle/working/restore_test

## Important limitations
- Kaggle does not silently write into the iPhone local Files storage. The user must download the finished ZIP from Kaggle and choose Save to Files. This is the one unavoidable device-side action.
- Kaggle session storage is temporary. Save a notebook version and download important ZIPs before ending the session.
- The helper is milestone-triggered, not yet wired into every cell of the user's personal Kaggle notebook. That requires editing the exact notebook file.
- Secret-like files and common credential directories are excluded. Review the manifest and confirm that required datasets and model checkpoints are present.
- Do not claim a backup is complete until BACKUP_VERIFIED appears and the ZIP is visible in Kaggle Output.