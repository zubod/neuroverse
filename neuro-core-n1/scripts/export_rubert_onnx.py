"""Export a fine-tuned RuBERT-tiny2 auxiliary encoder to validated ONNX INT8.

The export is a mobile inference experiment. It does not imply integration into
the live NEUROVERSE runtime; browser compatibility must still be measured on
the target iPhone.
"""
from __future__ import annotations

import argparse
import json
import inspect
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _load_validation_texts(path, limit):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("validation row contains empty text")
            rows.append(text)
            if len(rows) >= limit:
                break
    if not rows:
        raise ValueError("no validation examples available for ONNX parity check")
    return rows


class _LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits


def export_and_validate(model_dir, validation_jsonl, output_dir, sample_count=64, min_top1_agreement=0.95):
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty; refusing to overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    wrapper = _LogitsOnly(model).eval()

    sample_texts = _load_validation_texts(validation_jsonl, sample_count)
    encoded = tokenizer(
        sample_texts[0],
        return_tensors="pt",
        padding="max_length",
        max_length=32,
        truncation=False,
    )
    if "token_type_ids" not in encoded:
        raise ValueError("RuBERT tokenizer did not produce token_type_ids")
    dummy = (encoded["input_ids"], encoded["attention_mask"], encoded["token_type_ids"])

    fp32_path = output_dir / "model.fp32.onnx"
    int8_path = output_dir / "model.int8.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "token_type_ids": {0: "batch", 1: "sequence"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        **({"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}),
    )
    onnx.checker.check_model(str(fp32_path))
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    onnx.checker.check_model(str(int8_path))

    session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    matches = 0
    max_abs_diff = 0.0
    for text in sample_texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=False)
        if "token_type_ids" not in inputs:
            raise ValueError("RuBERT tokenizer did not produce token_type_ids")
        with torch.no_grad():
            torch_logits = wrapper(
                inputs["input_ids"],
                inputs["attention_mask"],
                inputs["token_type_ids"],
            ).cpu().numpy()
        ort_inputs = {key: value.cpu().numpy() for key, value in inputs.items()}
        ort_logits = session.run(["logits"], ort_inputs)[0]
        if torch_logits.shape != ort_logits.shape:
            raise ValueError("PyTorch and ONNX output shapes differ")
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(torch_logits - ort_logits))))
        matches += int(int(np.argmax(torch_logits, axis=-1)[0]) == int(np.argmax(ort_logits, axis=-1)[0]))

    agreement = matches / len(sample_texts)
    report = {
        "model_type": "cointegrated/rubert-tiny2",
        "export_format": "ONNX",
        "quantization": "dynamic QInt8 per-channel weights",
        "opset": 17,
        "runtime_provider_tested": "CPUExecutionProvider",
        "validation_examples": len(sample_texts),
        "top1_agreement_with_pytorch": agreement,
        "max_absolute_logit_difference": max_abs_diff,
        "min_top1_agreement": min_top1_agreement,
        "onnx_pytorch_parity_gate_passed": agreement >= min_top1_agreement,
        "browser_runtime_integration": "not tested",
        "n1_eight_class_checkpoint": False,
        "artifacts": {
            "fp32_onnx": "temporary parity reference; removed after a passing gate",
            "int8_onnx": int8_path.name,
        },
    }
    (output_dir / "onnx_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if agreement < min_top1_agreement:
        raise RuntimeError(
            f"ONNX INT8 parity gate failed: {agreement:.3f} < {min_top1_agreement:.3f}"
        )
    fp32_path.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--min-top1-agreement", type=float, default=0.95)
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error("--sample-count must be positive")
    if not 0 < args.min_top1_agreement <= 1:
        parser.error("--min-top1-agreement must be in (0, 1]")
    report = export_and_validate(
        args.model_dir,
        args.validation_jsonl,
        args.output_dir,
        sample_count=args.sample_count,
        min_top1_agreement=args.min_top1_agreement,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
