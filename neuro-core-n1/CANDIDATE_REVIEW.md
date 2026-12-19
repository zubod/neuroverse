# Candidate review — initial pass

Checked against the model cards on 2026-12-19. These are candidate facts, not benchmark results.

| Candidate | Public model facts | Strength for N1 | Main drawback | Initial disposition |
|---|---|---|---|---|
| Mossez-100M-Instruct | 100,098,048 params; Russian + English; 12 layers; 768 hidden; 1,024 context; 32,007 vocab; Apache-2.0 | Directly aligned languages, small vocabulary/context, Llama-compatible, clean research checkpoint | Its authors explicitly describe it as experimental and not reliable or production-ready | **Primary candidate to benchmark first** |
| Jarvis-138M | ~138.4M params; Russian-first; 1,024 context; 32,768 vocab; custom PyTorch implementation and checkpoint | Russian-centric and transparent architecture/training pipeline | Not a Transformers AutoModel checkpoint; custom inference/export path increases integration work | Secondary Russian-language comparator |
| SmolLM2-135M-Instruct | 135M family member; Apache-2.0; Transformers.js/ONNX ecosystem | Strong compact-model tooling and useful instruction-tuning reference | Model card says it primarily understands and generates English | Runtime/tooling reference, not primary language base |
| Qwen2.5-0.5B-Instruct | ~0.5B params; multilingual instruction model | Useful teacher/reference for generating and checking examples | Far too large for the target bundle in its current ONNX form | Teacher/reference only; never bundled |

## Sources

- Mossez model card: https://huggingface.co/mossez-systems/Mossez-100M-Instruct
- Jarvis model card: https://huggingface.co/Eragon1/jarvis-138m
- Jarvis implementation: https://github.com/lubenkov/jarvis
- SmolLM2 model card: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
- Qwen model card: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

## Important size clarification

Mossez is listed as a clean FP32 master. 100,098,048 parameters at four bytes each imply roughly 400 MB of raw FP32 weight data before metadata. This is not the final bundle. A 4-bit representation is a plausible route below 200 MB, but actual file size, quality loss, tokenizer/runtime overhead, and iPhone memory must be measured after export. Do not promise the 200 MB target until the complete artifact has been built and measured.

## Selection rule

Mossez is the first benchmark candidate, not an irrevocable choice. Run every candidate through the same held-out Russian-first task-selection, JSON validity, forbidden-action, and recovery tests. Choose the best model that meets the mobile size and memory budget. If all small candidates fail the task-quality threshold, keep the deterministic planner rather than shipping a weak model.
