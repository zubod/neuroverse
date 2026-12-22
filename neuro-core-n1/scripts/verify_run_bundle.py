#!/usr/bin/env python3
"""Verify a NEURO CORE experiment bundle against its frozen SHA-256 manifest."""
import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath


MANIFEST_NAME = "run_manifest.json"
CONTEXT_NAME = "run_context.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strict_json_loads(payload):
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON object key: {key}")
            result[key] = value
        return result
    return json.loads(payload, object_pairs_hook=reject_duplicate_keys)


def validate_relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("manifest path must be a non-empty canonical POSIX relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"manifest path is not canonical and relative: {value!r}")
    return path


def reject_symlink_components(path, label):
    candidate = Path(path).absolute()
    cursor = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"{label} path contains a symlink: {cursor}")


def verify_run_bundle(directory, expected_git_commit=None):
    root_input = Path(directory).absolute()
    reject_symlink_components(root_input, "run bundle root")
    root = root_input
    if not root.is_dir():
        raise ValueError("run bundle root is not a directory")

    manifest_path = root / MANIFEST_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("run manifest is missing or symlinked")
    manifest = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("run manifest must be a JSON object")

    context_path = root / CONTEXT_NAME
    if context_path.is_symlink() or not context_path.is_file():
        raise ValueError("run context is missing or symlinked")
    context = strict_json_loads(context_path.read_text(encoding="utf-8"))
    if not isinstance(context, dict):
        raise ValueError("run context must be a JSON object")

    required_context = {
        "run_id", "repository", "branch", "git_commit", "git_tree_sha",
        "git_remote_url", "git_worktree_clean", "model_id", "model_revision",
        "train_dataset_sha256", "eval_dataset_sha256", "generation_eval_dataset_sha256",
        "training_rows", "evaluation_rows", "generation_evaluation_rows", "provenance",
    }
    if not required_context.issubset(context):
        raise ValueError(f"run context lacks required provenance fields: {sorted(required_context - set(context))}")
    if context["repository"] != "zubod/neuroverse" or context["branch"] != "feature/core-evolution":
        raise ValueError("run context repository or branch is not the approved research source")
    if not isinstance(context["git_commit"], str) or not GIT_SHA_RE.fullmatch(context["git_commit"]):
        raise ValueError("run context git commit is missing or malformed")
    if not isinstance(context["git_tree_sha"], str) or not GIT_SHA_RE.fullmatch(context["git_tree_sha"]):
        raise ValueError("run context git tree SHA is missing or malformed")
    remote = context["git_remote_url"]
    if not isinstance(remote, str) or not remote.rstrip("/").endswith("zubod/neuroverse.git"):
        raise ValueError("run context origin remote is not the expected NEUROVERSE repository")
    if context["git_worktree_clean"] is not True:
        raise ValueError("run context was captured from a dirty Git worktree")
    if context["model_id"] != "mossez-systems/Mossez-100M-Instruct":
        raise ValueError("run context model ID is not the approved pinned SFT candidate")
    if context["model_revision"] != "6cd0780140510ed618e05256fe178196d50e0ee9":
        raise ValueError("run context model revision is not the approved immutable candidate revision")
    for key in ("train_dataset_sha256", "eval_dataset_sha256", "generation_eval_dataset_sha256"):
        if not isinstance(context[key], str) or not SHA256_RE.fullmatch(context[key]):
            raise ValueError(f"run context dataset SHA-256 is missing or malformed: {key}")
    expected_rows = {"training_rows": 128, "evaluation_rows": 200, "generation_evaluation_rows": 24}
    for key, expected_count in expected_rows.items():
        if not isinstance(context[key], int) or isinstance(context[key], bool) or context[key] != expected_count:
            raise ValueError(f"run context row count is invalid for this pinned corpus: {key}")
    if context["provenance"] != "AI-authored / AI-reviewed; research-only":
        raise ValueError("run context data provenance is missing or unexpected")
    if expected_git_commit is not None and context["git_commit"] != expected_git_commit:
        raise ValueError("run bundle Git commit does not match the expected source commit")

    for key in required_context:
        if manifest.get(key) != context.get(key):
            raise ValueError(f"run manifest provenance differs from run_context.json: {key}")

    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("run manifest file inventory is missing or empty")
    expected = {}
    folded = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "size_bytes", "sha256"}:
            raise ValueError("run manifest file entry is malformed")
        relative = validate_relative_path(entry["path"])
        name = relative.as_posix()
        if name.casefold() == MANIFEST_NAME.casefold():
            raise ValueError("run manifest must not list itself or a case-colliding alias")
        if name in expected or name.casefold() in folded:
            raise ValueError(f"run manifest contains duplicate or case-colliding paths: {name}")
        folded.add(name.casefold())
        size = entry["size_bytes"]
        digest = entry["sha256"]
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"run manifest size is invalid: {name}")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ValueError(f"run manifest SHA-256 is invalid: {name}")
        expected[name] = (size, digest)

    actual = {}
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"run bundle contains a symlink: {item.relative_to(root).as_posix()}")
        if item.is_file():
            relative = item.relative_to(root).as_posix()
            if relative != MANIFEST_NAME:
                actual[relative] = item
        elif not item.is_dir():
            raise ValueError(f"run bundle contains a non-regular filesystem entry: {item.relative_to(root)}")

    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"run bundle inventory mismatch; missing={missing}, extra={extra}")

    total_bytes = 0
    for name, item_path in actual.items():
        expected_size, expected_hash = expected[name]
        actual_size = item_path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(f"run bundle size mismatch: {name}")
        actual_hash = sha256_file(item_path)
        if actual_hash != expected_hash:
            raise ValueError(f"run bundle SHA-256 mismatch: {name}")
        total_bytes += actual_size

    file_count = manifest.get("file_count")
    if not isinstance(file_count, int) or isinstance(file_count, bool) or file_count != len(expected):
        raise ValueError("run manifest file_count does not match its inventory")
    dataset_bindings = {
        "datasets/train_ai_reviewed_v3.jsonl": context["train_dataset_sha256"],
        "datasets/eval_ai_reviewed_v1.jsonl": context["eval_dataset_sha256"],
        "datasets/generation_eval_ai_reviewed_v1.jsonl": context["generation_eval_dataset_sha256"],
    }
    for name, expected_hash in dataset_bindings.items():
        if name not in expected or expected[name][1] != expected_hash:
            raise ValueError(f"run bundle dataset file is missing or not bound to run context: {name}")
    return {
        "verified": True,
        "run_id": context["run_id"],
        "repository": context["repository"],
        "branch": context["branch"],
        "git_commit": context["git_commit"],
        "file_count": len(expected),
        "total_bytes": total_bytes,
        "quality_claim_eligible": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", help="Run bundle directory containing run_manifest.json")
    parser.add_argument("--expected-git-commit", default=None)
    args = parser.parse_args()
    try:
        report = verify_run_bundle(args.directory, args.expected_git_commit)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
