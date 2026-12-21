import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from train_task_classifier import encode_features, format_prompt


class FakeTokenizer:
    chat_template = "fake-template"

    def __init__(self):
        self.template_tokenize = None
        self.add_special_tokens = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.template_tokenize = tokenize
        self.add_generation_prompt = add_generation_prompt
        return "<bos><system>rules</system><user>telemetry</user><assistant>"

    def __call__(self, prompts, return_tensors, padding, truncation, add_special_tokens):
        self.add_special_tokens = add_special_tokens
        self.prompts = prompts
        batch_size = len(prompts)
        return {
            "input_ids": torch.tensor([[1, 2, 3]] * batch_size),
            "attention_mask": torch.tensor([[1, 1, 1]] * batch_size),
        }


class FakeModel:
    def eval(self):
        return self

    def __call__(self, **encoded):
        batch, sequence = encoded["input_ids"].shape
        return SimpleNamespace(
            last_hidden_state=torch.ones((batch, sequence, 4), dtype=torch.float32)
        )


class ClassifierPromptEncodingTests(unittest.TestCase):
    def test_chat_template_is_rendered_as_text_before_tokenization(self):
        tokenizer = FakeTokenizer()
        messages = [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "telemetry"},
        ]
        rendered = format_prompt(tokenizer, messages)
        self.assertIsInstance(rendered, str)
        self.assertEqual(tokenizer.template_tokenize, False)
        self.assertTrue(tokenizer.add_generation_prompt)

    def test_rendered_template_is_not_given_duplicate_special_tokens(self):
        tokenizer = FakeTokenizer()
        examples = [{
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "telemetry"},
            ]
        }]
        features = encode_features(
            FakeModel(), tokenizer, examples, torch.device("cpu"),
            max_length=16, batch_size=1
        )
        self.assertFalse(tokenizer.add_special_tokens)
        self.assertEqual(features.shape, (1, 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
