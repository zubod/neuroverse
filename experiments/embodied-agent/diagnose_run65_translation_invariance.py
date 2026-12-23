"""Read-only global-translation invariance audit for immutable Run-65 policies.

Moves the agent, nearest plant, water geometry and water-center task together.
Relative observations and resource distances remain unchanged; only absolute x/y
channels change. No environment steps, optimizer steps, training or checkpoint writes.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

PROBE_SHA256 = "296d8a12166bbbaa0efc91b46c3ff5aa9146ddc5fff8bdbe4e5d97c90fb3e975"
WATER_CENTERS = ((8, 23), (8, 23), (23, 8), (23, 8))
OFFSETS = ((4, 0), (-4, 0), (0, 4), (0, -4))


def load_state(path: Path):
    with zipfile.ZipFile(path) as archive:
        return torch.load(io.BytesIO(archive.read("policy.pth")),
                          map_location="cpu", weights_only=True)


def policy_distribution(state, observations: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        hidden = torch.tanh(torch.nn.functional.linear(
            observations, state["mlp_extractor.policy_net.0.weight"],
            state["mlp_extractor.policy_net.0.bias"]))
        hidden = torch.tanh(torch.nn.functional.linear(
            hidden, state["mlp_extractor.policy_net.2.weight"],
            state["mlp_extractor.policy_net.2.bias"]))
        logits = torch.nn.functional.linear(
            hidden, state["action_net.weight"], state["action_net.bias"])
        return torch.softmax(logits, dim=1).cpu().numpy()


def drink_probability(state, observations: torch.Tensor) -> np.ndarray:
    return policy_distribution(state, observations)[:, 9]


def distribution_metrics(base, shifted, valid):
    p, q = base[valid], shifted[valid]
    eps = 1e-8
    difference = np.abs(q - p)
    return {
        "valid_probes": int(valid.sum()),
        "mean_total_variation": float((0.5 * difference.sum(axis=1)).mean()),
        "mean_kl_base_to_translated": float(
            (p * (np.log(p + eps) - np.log(q + eps))).sum(axis=1).mean()),
        "mean_max_action_probability_delta": float(difference.max(axis=1).mean()),
        "argmax_agreement": float((p.argmax(axis=1) == q.argmax(axis=1)).mean()),
        "mean_absolute_delta_by_action": difference.mean(axis=0).tolist(),
    }


def translated_bank(observations, metadata, dx, dy):
    translated = observations.clone()
    valid = np.zeros(len(metadata), dtype=bool)
    boundary_safe = np.zeros(len(metadata), dtype=bool)
    for index, row in enumerate(metadata):
        cx, cy = WATER_CENTERS[int(row["task_index"])]
        x, y = int(row["x"]), int(row["y"])
        plant_x = x + float(observations[index, 6]) * 31.0
        plant_y = y + float(observations[index, 7]) * 31.0
        water_x = x + float(observations[index, 10]) * 31.0
        water_y = y + float(observations[index, 11]) * 31.0
        shifted = ((x + dx, y + dy), (plant_x + dx, plant_y + dy),
                   (water_x + dx, water_y + dy), (cx + dx, cy + dy))
        in_world = all(-1e-5 <= px <= 31.0 + 1e-5 and
                       -1e-5 <= py <= 31.0 + 1e-5 for px, py in shifted)
        center_valid = 2 <= cx + dx < 30 and 2 <= cy + dy < 30
        if not (in_world and center_valid):
            continue
        valid[index] = True
        # Boundary-safe subset: neither original nor translated agent can have
        # a clipped/no-op move in any of the eight directions. This removes
        # legitimate action-availability changes caused by proximity to edges.
        x2, y2 = x + dx, y + dy
        boundary_safe[index] = (
            1 <= x <= 30 and 1 <= y <= 30 and
            1 <= x2 <= 30 and 1 <= y2 <= 30
        )
        translated[index, 3] = 2.0 * x2 / 31.0 - 1.0
        translated[index, 4] = 2.0 * y2 / 31.0 - 1.0

    if np.any(boundary_safe & ~valid):
        raise AssertionError("boundary-safe probes must be valid translated probes")
    invariant_channels = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    if not torch.equal(translated[valid][:, invariant_channels],
                       observations[valid][:, invariant_channels]):
        raise AssertionError("translation changed non-coordinate observation features")
    return translated, valid, boundary_safe


def metrics(base, shifted, valid):
    delta = shifted[valid] - base[valid]
    return {
        "valid_probes": int(valid.sum()),
        "mean_signed_delta": float(delta.mean()),
        "mean_absolute_delta": float(np.abs(delta).mean()),
        "p95_absolute_delta": float(np.quantile(np.abs(delta), 0.95)),
        "correlation": float(np.corrcoef(shifted[valid], base[valid])[0, 1]),
    }


def locate_artifact_file(filename: str) -> Path:
    """Find a downloaded artifact member regardless of action path nesting."""
    matches = [p for p in Path.cwd().rglob(filename) if ".git" not in p.parts]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one downloaded {filename}; found {len(matches)}: "
            + ", ".join(str(p) for p in matches[:10])
        )
    return matches[0]


def main():
    root = Path("artifacts")
    output = root / "run65_translation_audit"
    output.mkdir(parents=True, exist_ok=True)

    arrays_path = locate_artifact_file("fixed_state_policy_arrays.npz")
    arrays_hash = hashlib.sha256(arrays_path.read_bytes()).hexdigest()
    arrays = np.load(arrays_path)
    observations_np = arrays["observations"]
    metadata = json.loads(str(arrays["metadata_json"]))
    canonical = hashlib.sha256(
        observations_np.tobytes(order="C") +
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if canonical != PROBE_SHA256:
        raise RuntimeError(f"probe bank hash mismatch: {canonical}")
    observations = torch.from_numpy(observations_np).float()

    translated = {offset: translated_bank(observations, metadata, *offset)
                  for offset in OFFSETS}
    rows, checkpoint_hashes = [], {}
    for seed in (101, 202, 303):
        for method, frozen_prefix, adapted_prefix in (
            ("reptile", "reptile_ppo", "adapted_reptile"),
            ("ppo", "multitask_ppo_baseline", "adapted_multitask"),
        ):
            models = [("frozen", None, f"{frozen_prefix}_seed_{seed}.zip")]
            models.extend(("adapted", task, f"{adapted_prefix}_seed_{seed}_task_{task}.zip")
                          for task in range(4))
            for phase, task, filename in models:
                path = locate_artifact_file(filename)
                checkpoint_hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
                state = load_state(path)
                base_distribution = policy_distribution(state, observations)
                base = base_distribution[:, 9]
                for (dx, dy), (shifted_bank, valid, boundary_safe) in translated.items():
                    shifted_distribution = policy_distribution(state, shifted_bank)
                    shifted = shifted_distribution[:, 9]
                    row = {"method": method, "seed": seed, "phase": phase,
                           "task": task, "offset": [dx, dy],
                           **metrics(base, shifted, valid),
                           "full_policy_distribution": distribution_metrics(
                               base_distribution, shifted_distribution, valid),
                           "boundary_safe_probes": int(boundary_safe.sum()),
                           "boundary_safe_policy_distribution": distribution_metrics(
                               base_distribution, shifted_distribution, boundary_safe)}
                    for label, mask in (
                        ("high_thirst", np.array([m["thirst"] >= 65 for m in metadata])),
                        ("near_water", np.array([m["distance"] == 1 for m in metadata])),
                        ("far_water", np.array([m["distance"] == 20 for m in metadata])),
                    ):
                        row[label] = metrics(base, shifted, valid & mask)
                    rows.append(row)

    summary = {}
    for method in ("reptile", "ppo"):
        summary[method] = {}
        for phase in ("frozen", "adapted"):
            selected = [r for r in rows if r["method"] == method and r["phase"] == phase]
            summary[method][phase] = {
                "mean_absolute_delta": float(np.mean([r["mean_absolute_delta"] for r in selected])),
                "mean_p95_absolute_delta": float(np.mean([r["p95_absolute_delta"] for r in selected])),
                "mean_valid_probes": float(np.mean([r["valid_probes"] for r in selected])),
                "minimum_valid_probes": min(r["valid_probes"] for r in selected),
                "boundary_safe_mean_total_variation": float(np.mean([
                    r["boundary_safe_policy_distribution"]["mean_total_variation"] for r in selected
                ])),
                "boundary_safe_mean_kl": float(np.mean([
                    r["boundary_safe_policy_distribution"]["mean_kl_base_to_translated"] for r in selected
                ])),
                "boundary_safe_argmax_agreement": float(np.mean([
                    r["boundary_safe_policy_distribution"]["argmax_agreement"] for r in selected
                ])),
                "mean_boundary_safe_probes": float(np.mean([r["boundary_safe_probes"] for r in selected])),
                "minimum_boundary_safe_probes": min(r["boundary_safe_probes"] for r in selected),
            }
        summary[method]["adapted_by_seed"] = {}
        for seed in (101, 202, 303):
            selected = [r for r in rows if r["method"] == method and
                        r["phase"] == "adapted" and r["seed"] == seed]
            summary[method]["adapted_by_seed"][str(seed)] = {
                "mean_absolute_delta": float(np.mean([r["mean_absolute_delta"] for r in selected])),
                "mean_p95_absolute_delta": float(np.mean([r["p95_absolute_delta"] for r in selected])),
            }

    report = {
        "experiment": "Run65 valid global-translation invariance audit with full action-vector decomposition and boundary-safe subset",
        "source_probe_bank_sha256": canonical,
        "source_arrays_file_sha256": arrays_hash,
        "probe_count": len(metadata),
        "translation_offsets": [list(x) for x in OFFSETS],
        "boundary_safe_definition": "Subset where both original and translated agent positions have at least one cell of margin to every world edge, so none of the eight movement actions is clipped; resource and water geometry must also remain in-bounds as in the full valid set.",
        "method": ("Translate agent, nearest plant, water geometry and water-center task by "
                   "the same offset. Preserve needs, relative direction, resource distances and "
                   "all non-coordinate observation channels; exclude probes whose translated "
                   "agent/resource/center coordinates leave world bounds."),
        "training_performed": False, "optimizer_steps_performed": False,
        "environment_steps_performed": False, "checkpoints_modified": False,
        "checkpoints_saved": False, "models_promoted": False,
        "checkpoint_sha256": checkpoint_hashes, "summary": summary, "groups": rows,
    }
    destination = output / "translation_invariance.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"probe_bank_sha256": canonical, "summary": summary,
                      "report": str(destination),
                      "report_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()},
                     indent=2))


if __name__ == "__main__":
    main()
