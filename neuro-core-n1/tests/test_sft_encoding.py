import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from sft_encoding import assistant_end_token_id, encode_example


class TinyTokenizer:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 2

    def get_vocab(self):
        return {"<|end|>": 3}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(char) % 50 + 4 for char in text]}


class SFTEncodingTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TinyTokenizer()
        self.messages = [
            {"role": "system", "content": "SYSTEM RULES"},
            {"role": "user", "content": "USER REQUEST"},
            {"role": "assistant", "content": '{"task":"record_baseline"}'},
        ]

    def test_assistant_only_labels_mask_prompt_and_padding(self):
        result = encode_example(self.tokenizer, self.messages, 100, 3)
        prompt_length = len(self.tokenizer(
            "<|system|>\\nSYSTEM RULES\\n<|user|>\\nUSER REQUEST\\n<|assistant|>\\n",
            add_special_tokens=False,
        )["input_ids"])
        self.assertTrue(all(x == -100 for x in result["labels"][:prompt_length]))
        self.assertEqual(result["labels"][prompt_length], result["input_ids"][prompt_length])
        self.assertEqual(result["input_ids"][-1], 0)
        self.assertEqual(result["labels"][-1], -100)
        self.assertEqual(result["attention_mask"][-1], 0)

    def test_long_prompt_is_rejected_not_truncated(self):
        with self.assertRaisesRegex(ValueError, "rather than truncating"):
            encode_example(self.tokenizer, self.messages, 10, 3)

    def test_missing_pad_id_is_rejected(self):
        self.tokenizer.pad_token_id = None
        with self.assertRaisesRegex(ValueError, "pad_token_id"):
            encode_example(self.tokenizer, self.messages, 100, 3)

    def test_special_end_token_is_preferred(self):
        self.assertEqual(assistant_end_token_id(self.tokenizer), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
