# Autonomous Kaggle → Google Drive backups

This workflow creates a timestamped ZIP, verifies its manifest and SHA-256
checksums, uploads it to Google Drive, then reads the Drive file metadata back.
It never overwrites an earlier archive. Failed uploads return a non-zero exit
code; keep the local archive and retry rather than treating the backup as done.

## One-time authorization (required)

Fully unattended uploads are possible after a one-time Google OAuth grant.
Google requires the account owner to authorize access; no safe system can
silently bypass that consent.

1. In Google Cloud Console, create/select a project and enable **Google Drive API**.
2. Configure the OAuth consent screen for your account and create an OAuth
   client of type **Desktop app**.
3. Obtain an OAuth refresh token for the scope
   `https://www.googleapis.com/auth/drive.file`. Keep the client secret and
   refresh token private. Never commit them or place them in a notebook cell.
4. In Kaggle, open the notebook's **Add-ons → Secrets** and add:
   - `GOOGLE_CLIENT_ID`
   - `GOOGLE_CLIENT_SECRET`
   - `GOOGLE_REFRESH_TOKEN`
5. Grant the notebook access to those secrets. The script creates the
   `NEUROVERSE_BACKUPS` folder automatically on first upload.

This is a one-time setup per Kaggle account/environment. Tokens can be revoked
in Google Account security settings. If Google revokes the refresh token,
reauthorization is required.

## Run a checkpoint

From the repository root in Kaggle:

```bash
bash neuro-core-n1/scripts/backup_and_upload.sh /kaggle/working /kaggle/working/neuro-backups kaggle
```

For a project-specific workspace, replace `/kaggle/working` with that
workspace directory. The script exits successfully only after Google Drive
confirms the uploaded file's ID, name, size, and destination folder.

## Automation policy

Call the command after each durable milestone: dataset changes, training run,
checkpoint/model export, test suite, evaluation report, and before ending a
Kaggle session. Also call it after recovery from an interrupted run. For long
training jobs, invoke the same backup routine from the notebook immediately
after each checkpoint is written, not only at the end.

Do not upload credentials, tokens, private keys, or Kaggle secret files.
The ZIP builder excludes common secret filenames and cache folders, but review
the workspace contents and add project-specific exclusions before production use.

## Current limitation

The script is committed to the research branch and has not yet been executed
against the user's Google account or Kaggle Secrets. Do not report Drive backup
as active until a real upload returns `DRIVE_BACKUP_CONFIRMED`.
