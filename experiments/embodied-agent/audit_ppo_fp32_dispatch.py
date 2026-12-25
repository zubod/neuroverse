#!/usr/bin/env python3
"""Bounded real-model FP32 dispatch smoke test; no optimizer or checkpoint writes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SEED = 424242
CAPABILITIES = ("default", "avx2", "avx512")


def digest_arrays(named_arrays):
    h = hashlib.sha256()
    for name, array in named_arrays:
        h.update(name.encode("utf-8"))
        h.update(array.tobytes())
    return h.hexdigest()


def worker():
    # Torch is imported only in the child process, after ATEN_CPU_CAPABILITY
    # has been set by the parent.
    import numpy as np
    import torch
    from sb3_contrib.common.maskable.utils import get_action_masks
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import DummyVecEnv

    from environment_v2 import EmbodiedSurvivalEnvV2
    from train_maskable_ppo_v2 import make_maskable_ppo
    from train_transfer import META_TRAIN_TASKS

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.deterministic = True
    set_random_seed(SEED, using_cuda=False)

    env = DummyVecEnv([
        lambda: EmbodiedSurvivalEnvV2(task_configs=META_TRAIN_TASKS)
    ])
    env.seed(SEED)
    model = make_maskable_ppo(env, SEED)
    # Torch's seeded CPU initializer can itself vary with ATen dispatch.
    # Replace every policy parameter from a NumPy-generated fixed tensor bank
    # so the arithmetic comparison starts from byte-identical model weights.
    rng = np.random.default_rng(SEED)
    with torch.no_grad():
        for _, parameter in sorted(model.policy.named_parameters()):
            fixed = (rng.standard_normal(tuple(parameter.shape)).astype(np.float32) * 0.02)
            parameter.copy_(torch.from_numpy(fixed).to(device=parameter.device))
    observations = env.reset()
    action_masks = get_action_masks(env)
    obs_tensor, _ = model.policy.obs_to_tensor(observations)
    actions = torch.as_tensor(
        np.argmax(action_masks, axis=1),
        dtype=torch.long,
        device=obs_tensor.device,
    )

    values, log_prob, entropy = model.policy.evaluate_actions(
        obs_tensor, actions, action_masks=action_masks
    )
    loss = values.float().square().mean() - log_prob.float().mean() - 0.01 * entropy.float().mean()
    loss.backward()

    parameters = list(model.policy.named_parameters())
    gradients = [(name, p.grad.detach().cpu().contiguous().numpy())
                 for name, p in parameters if p.grad is not None]
    output_arrays = [
        ("values", values.detach().cpu().contiguous().numpy()),
        ("log_prob", log_prob.detach().cpu().contiguous().numpy()),
        ("entropy", entropy.detach().cpu().contiguous().numpy()),
    ]
    parameter_arrays = [
        (name, p.detach().cpu().contiguous().numpy())
        for name, p in parameters
    ]
    all_tensors = [p for _, p in parameters]
    all_tensors += [values, log_prob, entropy, obs_tensor]
    all_tensors += [p.grad for _, p in parameters if p.grad is not None]
    dtype_names = sorted({str(t.dtype) for t in all_tensors})
    finite = all(bool(torch.isfinite(t).all()) for t in all_tensors)

    gradient_l2 = float(np.sqrt(sum(float(np.square(g.astype(np.float64)).sum())
                                    for _, g in gradients)))
    output_vector = np.concatenate([
        np.asarray(a, dtype=np.float64).reshape(-1) for _, a in output_arrays
    ])
    result = {
        "capability": os.environ.get("ATEN_CPU_CAPABILITY", "default"),
        "torch_version": torch.__version__,
        "native_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_num_threads": torch.get_num_threads(),
        "parameter_dtype_set": sorted({str(p.dtype) for p in all_tensors[:len(parameters)]}),
        "all_tensor_dtype_set": dtype_names,
        "bf16_tensor_count": sum(str(t.dtype) == "torch.bfloat16" for t in all_tensors),
        "all_tensors_finite": finite,
        "parameter_sha256": digest_arrays(parameter_arrays),
        "gradient_sha256": digest_arrays(gradients),
        "output_sha256": digest_arrays(output_arrays),
        "output_vector": output_vector.tolist(),
        "gradient_l2": gradient_l2,
        "loss": float(loss.detach().cpu()),
        "action_mask": action_masks.astype(np.uint8).tolist(),
        "training_performed": False,
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    env.close()
    print(json.dumps(result, sort_keys=True))


def main():
    if "--worker" in sys.argv:
        worker()
        return

    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
    flags_line = next((line.split(":", 1)[1] for line in cpuinfo.splitlines()
                       if line.startswith("flags")), "")
    flags = set(flags_line.split())
    supported = ["default"]
    if "avx2" in flags:
        supported.append("avx2")
    avx512_required = {"avx512f", "avx512cd", "avx512dq", "avx512bw", "avx512vl"}
    if avx512_required.issubset(flags):
        supported.append("avx512")

    results = []
    for capability in supported:
        env = os.environ.copy()
        env["ATEN_CPU_CAPABILITY"] = capability
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[key] = "1"
        completed = subprocess.run(
            [sys.executable, __file__, "--worker"],
            env=env, text=True, capture_output=True, check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"{capability} worker failed ({completed.returncode}):\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )
        results.append(json.loads(completed.stdout.strip().splitlines()[-1]))

    reference = next(item for item in results if item["capability"] == "default")
    comparisons = []
    ref = reference["output_vector"]
    for item in results:
        values = item["output_vector"]
        max_abs = max((abs(a - b) for a, b in zip(ref, values)), default=0.0)
        comparisons.append({
            "capability": item["capability"],
            "parameter_hash_matches_default": item["parameter_sha256"] == reference["parameter_sha256"],
            "max_abs_output_delta_vs_default": max_abs,
            "gradient_l2_relative_delta_vs_default": (
                abs(item["gradient_l2"] - reference["gradient_l2"])
                / max(abs(reference["gradient_l2"]), 1e-30)
            ),
        })

    passed = all(
        item["all_tensors_finite"]
        and item["parameter_dtype_set"] == ["torch.float32"]
        and item["all_tensor_dtype_set"] == ["torch.float32"]
        and item["bf16_tensor_count"] == 0
        and item["parameter_sha256"] == reference["parameter_sha256"]
        for item in results
    )
    report = {
        "audit": "real MaskablePPO FP32 forward/backward CPU dispatch smoke test",
        "status": "passed" if passed else "failed",
        "capabilities_tested": supported,
        "capabilities_skipped": sorted(set(CAPABILITIES) - set(supported)),
        "comparison_to_default": comparisons,
        "runs": [{k: v for k, v in item.items() if k != "output_vector"} for item in results],
        "acceptance": {
            "all_model_parameters_observations_outputs_and_gradients_are_fp32": passed,
            "bf16_tensors_in_actual_model_path": 0,
            "same_initial_parameters_across_dispatch_modes": all(
                item["parameter_sha256"] == reference["parameter_sha256"] for item in results
            ),
            "exact_cross_isa_output_identity_required": False,
        },
        "training_performed": False,
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
        "production_or_browser_simulation_changed": False,
    }
    out = Path("artifacts/ppo_fp32_dispatch_audit")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
