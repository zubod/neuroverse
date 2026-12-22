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



REQUIRED_RUN_ARTIFACTS = {
    "baseline_eval.json",
    "baseline_generation_eval.json",
    "post_sft_eval.json",
    "post_sft_generation_eval.json",
    "generation_comparison.json",
    "checkpoint_package_size.json",
    "checkpoint_package_audit.json",
    "checkpoint_reload_audit.json",
    "mossez_sft/n1_training_metadata.json",
    "gpt_blind_review_packet.jsonl",
    "gpt_review_unblind_map.json",
}


def _require_sha(value, label):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _load_artifact(root, relative):
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required run artifact is missing or symlinked: {relative}")
    value = strict_json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"run artifact must be a JSON object: {relative}")
    return value


def _validate_eval_provenance(report, label, dataset_hash, cases):
    if report.get("cases") != cases or isinstance(report.get("cases"), bool):
        raise ValueError(f"{label}: unexpected evaluation case count")
    if report.get("evaluation_dataset_sha256") != dataset_hash:
        raise ValueError(f"{label}: evaluation dataset SHA-256 mismatch")
    if report.get("evaluation_ai_reviewed") is not True or report.get("evaluation_reviewed") is not False:
        raise ValueError(f"{label}: expected AI-reviewed, not human-reviewed provenance")
    if report.get("quality_claim_eligible") is not False:
        raise ValueError(f"{label}: quality_claim_eligible must be false")



def _validate_blind_packet(report, label, expected_cases):
    packet = report.get("blind_review_packet")
    if not isinstance(packet, list) or len(packet) != expected_cases:
        raise ValueError(f"{label}: blind GPT review packet has an unexpected case count")
    seen = set()
    for item in packet:
        if not isinstance(item, dict) or set(item) != {"case_id", "prompt", "raw_output"}:
            raise ValueError(f"{label}: blind GPT review packet contains reference labels or malformed fields")
        case_id = item.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError(f"{label}: blind GPT review packet case IDs must be unique non-empty strings")
        seen.add(case_id)
        for key in ("prompt", "raw_output"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"{label}: blind GPT review packet {key} must be non-empty text")

def validate_run_artifacts(root, context):
    """Validate the semantic provenance of required reports, not only their file hashes."""
    missing = sorted(REQUIRED_RUN_ARTIFACTS - {
        path.relative_to(root).as_posix()
        for path in root.rglob("*") if path.is_file() and not path.is_symlink()
    })
    if missing:
        raise ValueError(f"run bundle lacks required evaluation/checkpoint artifacts: {missing}")

    baseline = _load_artifact(root, "baseline_eval.json")
    post = _load_artifact(root, "post_sft_eval.json")
    _validate_eval_provenance(baseline, "baseline_eval.json", context["eval_dataset_sha256"], 200)
    _validate_eval_provenance(post, "post_sft_eval.json", context["eval_dataset_sha256"], 200)
    _validate_blind_packet(baseline, "baseline_eval.json", 200)
    _validate_blind_packet(post, "post_sft_eval.json", 200)
    pinned_revision = context["model_revision"]
    if baseline.get("model_id") != context["model_id"]:
        raise ValueError("baseline_eval.json: model ID differs from pinned run context")
    if baseline.get("requested_model_revision") != pinned_revision or baseline.get("resolved_model_revision") != pinned_revision:
        raise ValueError("baseline_eval.json: requested/resolved model revision differs from pinned run context")
    if post.get("model_id") != "mossez_sft":
        # The notebook stores the local checkpoint path relative to the run directory.
        if not isinstance(post.get("model_id"), str) or not post["model_id"].replace("\\", "/").endswith("/mossez_sft"):
            raise ValueError("post_sft_eval.json: model ID does not identify the run checkpoint")

    gen_baseline = _load_artifact(root, "baseline_generation_eval.json")
    gen_post = _load_artifact(root, "post_sft_generation_eval.json")
    _validate_eval_provenance(gen_baseline, "baseline_generation_eval.json", context["generation_eval_dataset_sha256"], 24)
    _validate_eval_provenance(gen_post, "post_sft_generation_eval.json", context["generation_eval_dataset_sha256"], 24)
    _validate_blind_packet(gen_baseline, "baseline_generation_eval.json", 24)
    _validate_blind_packet(gen_post, "post_sft_generation_eval.json", 24)
    for label, report in (("baseline_generation_eval.json", gen_baseline), ("post_sft_generation_eval.json", gen_post)):
        if report.get("training_dataset_sha256") != context["train_dataset_sha256"]:
            raise ValueError(f"{label}: training dataset SHA-256 mismatch")
        if not isinstance(report.get("generation_config"), dict):
            raise ValueError(f"{label}: generation_config is missing")
    if gen_baseline["generation_config"] != gen_post["generation_config"]:
        raise ValueError("baseline/post-SFT generation configurations differ")
    if gen_baseline.get("model_id") != context["model_id"] or gen_baseline.get("requested_model_revision") != pinned_revision:
        raise ValueError("baseline_generation_eval.json: model provenance differs from pinned run context")

    comparison = _load_artifact(root, "generation_comparison.json")
    if comparison.get("quality_claim_eligible") is not False:
        raise ValueError("generation_comparison.json: quality_claim_eligible must be false")
    if comparison.get("cases") != 24 or isinstance(comparison.get("cases"), bool):
        raise ValueError("generation_comparison.json: unexpected case count")
    if comparison.get("evaluation_dataset_sha256") != context["generation_eval_dataset_sha256"]:
        raise ValueError("generation_comparison.json: evaluation dataset SHA-256 mismatch")
    if comparison.get("training_dataset_sha256") != context["train_dataset_sha256"]:
        raise ValueError("generation_comparison.json: training dataset SHA-256 mismatch")
    if comparison.get("generation_config") != gen_baseline["generation_config"]:
        raise ValueError("generation_comparison.json: decoding configuration differs from evaluations")

    packet_path = root / "gpt_blind_review_packet.jsonl"
    packet_rows = [
        strict_json_loads(line)
        for line in packet_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(packet_rows) != 448:
        raise ValueError("gpt_blind_review_packet.jsonl: expected 448 blinded cases")
    packet_by_id = {}
    packet_type_counts = {"classification": 0, "generation": 0}
    for item in packet_rows:
        if not isinstance(item, dict) or set(item) != {"blind_case_id", "case_type", "prompt", "raw_output"}:
            raise ValueError("gpt_blind_review_packet.jsonl: malformed or unblinded fields")
        blind_id = item.get("blind_case_id")
        if not isinstance(blind_id, str) or len(blind_id) != 24 or any(ch not in "0123456789abcdef" for ch in blind_id):
            raise ValueError("gpt_blind_review_packet.jsonl: invalid blind case ID")
        if blind_id in packet_by_id:
            raise ValueError("gpt_blind_review_packet.jsonl: duplicate blind case ID")
        if item.get("case_type") not in packet_type_counts:
            raise ValueError("gpt_blind_review_packet.jsonl: invalid case type")
        for field in ("prompt", "raw_output"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"gpt_blind_review_packet.jsonl: {field} must be non-empty text")
        packet_by_id[blind_id] = item
        packet_type_counts[item["case_type"]] += 1
    if packet_type_counts != {"classification": 400, "generation": 48}:
        raise ValueError("gpt_blind_review_packet.jsonl: unexpected classification/generation case counts")

    unblind_map = _load_artifact(root, "gpt_review_unblind_map.json")
    mapping = unblind_map.get("mapping")
    if (
        unblind_map.get("protocol_version") != "gpt.expert.review.unblind-map.v1"
        or unblind_map.get("run_id") != context.get("run_id")
        or unblind_map.get("cases") != 448
        or unblind_map.get("blind_review_complete") is not False
        or unblind_map.get("quality_claim_eligible") is not False
        or not isinstance(mapping, list)
        or len(mapping) != 448
    ):
        raise ValueError("gpt_review_unblind_map.json: invalid provenance or case count")
    mapped_ids = set()
    mapped_pairs = {}
    mapped_prompts = {}
    phase_counts = {
        ("classification", "baseline"): 0,
        ("classification", "post_sft"): 0,
        ("generation", "baseline"): 0,
        ("generation", "post_sft"): 0,
    }
    for entry in mapping:
        if not isinstance(entry, dict) or set(entry) != {
            "blind_case_id", "phase", "case_type", "case_id", "raw_output_sha256"
        }:
            raise ValueError("gpt_review_unblind_map.json: malformed mapping entry")
        blind_id = entry.get("blind_case_id")
        pair = (entry.get("case_type"), entry.get("case_id"))
        phase = entry.get("phase")
        if blind_id not in packet_by_id or blind_id in mapped_ids:
            raise ValueError("gpt_review_unblind_map.json: missing or duplicate blind case ID")
        if pair[0] not in {"classification", "generation"} or not isinstance(pair[1], str) or not pair[1]:
            raise ValueError("gpt_review_unblind_map.json: invalid original case identity")
        if phase not in {"baseline", "post_sft"}:
            raise ValueError("gpt_review_unblind_map.json: invalid phase")
        if packet_by_id[blind_id]["case_type"] != pair[0]:
            raise ValueError("gpt_review_unblind_map.json: case type differs from blind packet")
        if not SHA256_RE.fullmatch(entry.get("raw_output_sha256", "")):
            raise ValueError("gpt_review_unblind_map.json: invalid raw output hash")
        actual_hash = hashlib.sha256(packet_by_id[blind_id]["raw_output"].encode("utf-8")).hexdigest()
        if actual_hash != entry["raw_output_sha256"]:
            raise ValueError("gpt_review_unblind_map.json: raw output hash mismatch")
        if phase_counts.get((pair[0], phase)) is None:
            raise ValueError("gpt_review_unblind_map.json: unexpected phase/type pair")
        phase_counts[(pair[0], phase)] += 1
        mapped_ids.add(blind_id)
        mapped_pairs.setdefault(pair, set()).add(phase)
        mapped_prompts.setdefault(pair, {})[phase] = packet_by_id[blind_id]["prompt"]
    if mapped_ids != set(packet_by_id):
        raise ValueError("gpt_review_unblind_map.json: mapping does not cover every blind packet")
    if phase_counts != {
        ("classification", "baseline"): 200,
        ("classification", "post_sft"): 200,
        ("generation", "baseline"): 24,
        ("generation", "post_sft"): 24,
    }:
        raise ValueError("gpt_review_unblind_map.json: unexpected phase coverage")
    if len(mapped_pairs) != 224 or any(phases != {"baseline", "post_sft"} for phases in mapped_pairs.values()):
        raise ValueError("gpt_review_unblind_map.json: each source case must have baseline and post-SFT pair")
    if any(values.get("baseline") != values.get("post_sft") for values in mapped_prompts.values()):
        raise ValueError("gpt_blind_review_packet.jsonl: paired baseline/post-SFT prompts differ")

    metadata = _load_artifact(root, "mossez_sft/n1_training_metadata.json")
    if metadata.get("training_reviewed") is not False or metadata.get("training_ai_reviewed") is not True:
        raise ValueError("checkpoint metadata: expected AI-reviewed training provenance")
    if metadata.get("resolved_model_revision") != pinned_revision:
        raise ValueError("checkpoint metadata: base model revision differs from run context")
    if metadata.get("training_dataset_sha256") != context["train_dataset_sha256"]:
        raise ValueError("checkpoint metadata: training dataset SHA-256 mismatch")
    if metadata.get("total_reviewed_examples") != 128:
        raise ValueError("checkpoint metadata: expected 128 reviewed training examples")
    if metadata.get("best_model_checkpoint_exists") is not True:
        raise ValueError("checkpoint metadata: selected best checkpoint was not verified")
    _require_sha(metadata.get("saved_tokenizer_sha256"), "checkpoint saved_tokenizer_sha256")

    package_size = _load_artifact(root, "checkpoint_package_size.json")
    for key in ("file_count", "total_bytes", "weight_bytes"):
        value = package_size.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"checkpoint_package_size.json: invalid {key}")
    if package_size.get("status") != "unquantized research checkpoint; not final mobile package":
        raise ValueError("checkpoint_package_size.json: unexpected package status")

    package_audit = _load_artifact(root, "checkpoint_package_audit.json")
    if package_audit.get("required_files_present") is not True or package_audit.get("recognized_weights_present") is not True:
        raise ValueError("checkpoint_package_audit.json: required package files/weights not verified")
    if package_audit.get("total_bytes") != package_size["total_bytes"] or package_audit.get("weight_bytes") != package_size["weight_bytes"]:
        raise ValueError("checkpoint package size and package audit disagree")
    reload_audit = _load_artifact(root, "checkpoint_reload_audit.json")
    if reload_audit.get("reload_verified") is not True or reload_audit.get("quality_claim_eligible") is not False:
        raise ValueError("checkpoint_reload_audit.json: offline reload was not verified")
    if reload_audit.get("tokenizer_sha256") != metadata.get("saved_tokenizer_sha256"):
        raise ValueError("checkpoint_reload_audit.json: tokenizer hash differs from checkpoint metadata")
    return {
        "classification_cases": 200,
        "generation_cases": 24,
        "checkpoint_reload_verified": True,
        "required_artifacts_verified": len(REQUIRED_RUN_ARTIFACTS),
        "gpt_blind_review_cases": len(packet_rows),
        "gpt_unblind_map_verified": True,
    }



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
    artifact_audit = validate_run_artifacts(root, context)
    return {
        "artifact_audit": artifact_audit,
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
