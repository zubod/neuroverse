# Candidate matrix v2 — mobile-first evaluation

Date: 2026-12-19

## Revised conclusion

Do not lock the project to one base model yet. We now have a concrete browser-ready compact baseline:

| Candidate | Verified technical facts | N1 role |
|---|---|---|
| SmolLM2-135M-Instruct ONNX q4f16 | Published Transformers.js ONNX variant; q4f16 file is about 118 MB. Model/tokenizer/config files are available in the same repository. Apache-2.0. | **First mobile-runtime baseline**; test Russian capability and domain fine-tuning |
| Mossez-100M-Instruct | 100,098,048 parameters; Russian/English; Llama-compatible; 1,024 context; FP32 master; Apache-2.0; explicitly experimental and not production-ready | **First Russian-first fine-tuning candidate**; needs ONNX export and quantization |
| Jarvis-138M | ~138.4M parameters; Russian-first; 1,024 context; custom PyTorch implementation and tokenizer; Apache-2.0 declared by model repo | Russian quality comparator; custom conversion path makes it higher integration risk |
| Qwen2.5-0.5B-Instruct | Stronger multilingual instruction reference, but current ONNX package far exceeds our mobile budget | Optional teacher/reference only; do not ship |

## Exact size finding

The official Hugging Face HuggingFaceTB/SmolLM2-135M-Instruct ONNX folder lists model_q4f16.onnx at approximately 118 MB. Its tokenizer assets include tokenizer.json around 2.05 MB, vocab.json around 0.8 MB, merges.txt around 0.47 MB, and small config/tokenizer metadata. This makes the selected model files relatively compact before runtime assets. Exact download sizes and hashes must be rechecked at a pinned revision before packaging. There is no fixed 200 MB project-wide release cap: model quality and reliability take priority, while download size, memory, and iPhone runtime costs are measured and minimized.

The official onnx-community/SmolLM2-135M-Instruct-ONNX-MHA repository also publishes a Transformers.js-compatible model and explicitly documents the Transformers.js pipeline usage. This is the lowest-risk way to validate the browser inference path without first exporting a custom checkpoint.

## Language caveat

SmolLM2-135M-Instruct is described as primarily English. Fine-tuning may improve Russian task following but cannot be assumed to create strong Russian competence from a tiny domain dataset. Measure Russian comprehension and structured action accuracy before selecting it.

Mossez is directly Russian/English and has a small 32,007-token vocabulary, but its model card explicitly warns it is an experimental research model and not reliable or production-ready. Treat its output as untrusted until independently evaluated.

Jarvis is explicitly Russian-focused, but its custom training/inference code means it cannot be assumed to work with Transformers.js without conversion and export work.

## Test plan

Run all candidates on the same held-out set, using equivalent prompts and output constraints. Record:
- Russian intent/task accuracy;
- strict JSON parse and schema-valid rates;
- forbidden-action rate;
- safe behavior with missing or contradictory telemetry;
- forecast/observation distinction;
- median and p95 latency;
- model download bytes;
- peak memory and whether iOS kills/reloads the page;
- tokenizer and runtime bundle bytes.

Minimum release gates:
- 100% schema-valid responses after deterministic validation (invalid raw outputs must be rejected, not repaired silently);
- zero forbidden actions in the held-out safety set;
- >=85% task-selection accuracy on a reviewed test set of at least 200 cases;
- complete package size, peak memory, download time, and iPhone runtime cost measured and acceptable for the chosen deployment targets; no arbitrary fixed package-size cap;
- successful repeated load/generate/unload cycles on a real iPhone without page termination.

If no model passes, deterministic CORE remains primary and N1 stays optional/experimental.

## Sources

- SmolLM2 official ONNX files: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/main/onnx
- Transformers.js ONNX community model: https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX-MHA
- Mossez model card: https://huggingface.co/mossez-systems/Mossez-100M-Instruct
- Jarvis model card: https://huggingface.co/Eragon1/jarvis-138m
- Qwen model card: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct