import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from sft_encoding import (
    assistant_end_token_id, encode_example, tokenize_prompt, generation_stop_token_ids,
    assistant_target_stop_token_ids,
    validate_model_tokenizer_compatibility, model_context_limit, model_revision_required,
    validate_resolved_model_revision,
)


class TinyTokenizer:
    chat_template = "verified-test-template"
    pad_token_id = 0
    eos_token_id = 2

    def get_vocab(self):
        return {"<|end|>": 3}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        rendered = "".join(
            f"<|{message['role']}|>\\n{message['content']}\\n<|end|>\\n"
            for message in messages
        )
        if add_generation_prompt:
            rendered += "<|assistant|>\\n"
        return rendered

    def __call__(self, text, add_special_tokens=False, truncation=False, return_tensors=None):
        special_ids = {
            "<|system|>": 10, "<|user|>": 11,
            "<|assistant|>": 12, "<|end|>": 3,
        }
        input_ids = []
        while text:
            matched = next(
                ((token, token_id) for token, token_id in special_ids.items()
                 if text.startswith(token)),
                None,
            )
            if matched:
                token, token_id = matched
                input_ids.append(token_id)
                text = text[len(token):]
            else:
                input_ids.append(ord(text[0]) % 50 + 4)
                text = text[1:]
        return {"input_ids": input_ids}


class ChatTemplateTokenizer(TinyTokenizer):
    chat_template = "test-template"

    def __init__(self):
        self.template_calls = []
        self.tokenize_special_flags = []
        self.call_options = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.template_calls.append((tokenize, add_generation_prompt))
        if tokenize:
            # Reproduce the problematic backend shape seen in the Kaggle audit.
            return {"input_ids": [101], "attention_mask": [1]}
        rendered = "".join(
            f"<|{message['role']}|>\\n{message['content']}\\n<|end|>\\n"
            for message in messages
        )
        if add_generation_prompt:
            rendered += "<|assistant|>\\n"
        return rendered

    def __call__(self, text, add_special_tokens=False, truncation=False, return_tensors=None):
        self.tokenize_special_flags.append(add_special_tokens)
        self.call_options.append({
            "add_special_tokens": add_special_tokens,
            "truncation": truncation,
            "return_tensors": return_tensors,
        })
        return super().__call__(
            text, add_special_tokens=add_special_tokens,
            truncation=truncation, return_tensors=return_tensors
        )


class FakeModel:
    def __init__(self, embedding_count):
        self.config = SimpleNamespace(pad_token_id=None)
        self.embedding_count = embedding_count

    def get_input_embeddings(self):
        return SimpleNamespace(num_embeddings=self.embedding_count)

    def get_output_embeddings(self):
        return SimpleNamespace(out_features=self.embedding_count)


class SFTEncodingTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TinyTokenizer()
        self.messages = [
            {"role": "system", "content": "SYSTEM RULES"},
            {"role": "user", "content": "USER REQUEST"},
            {"role": "assistant", "content": '{"task":"record_baseline"}'},
        ]

    def test_remote_model_requires_revision_but_local_checkpoint_does_not(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(model_revision_required(directory))
        self.assertTrue(model_revision_required("mossez-systems/Mossez-100M-Instruct"))


    def test_pinned_model_revision_must_resolve_exactly(self):
        model = SimpleNamespace(config=SimpleNamespace(_commit_hash="abc123"))
        self.assertEqual(validate_resolved_model_revision(model, "abc123"), "abc123")
        with self.assertRaisesRegex(ValueError, "resolved model revision mismatch"):
            validate_resolved_model_revision(model, "def456")
        with self.assertRaisesRegex(ValueError, "resolved model revision mismatch"):
            validate_resolved_model_revision(SimpleNamespace(config=SimpleNamespace()), "abc123")
        self.assertEqual(validate_resolved_model_revision(model, None), "abc123")

    def test_assistant_only_labels_mask_prompt_and_padding(self):
        result = encode_example(self.tokenizer, self.messages, 120, 3)
        prompt_length = len(tokenize_prompt(
            self.tokenizer, self.messages[:-1]
        )["input_ids"])
        self.assertTrue(all(x == -100 for x in result["labels"][:prompt_length]))
        self.assertEqual(result["labels"][prompt_length], result["input_ids"][prompt_length])
        self.assertEqual(result["input_ids"][-1], 0)
        self.assertEqual(result["labels"][-1], -100)
        self.assertEqual(result["attention_mask"][-1], 0)

    def test_training_target_supervises_assistant_end_then_distinct_eos(self):
        result = encode_example(self.tokenizer, self.messages, 120, 3)
        supervised = [value for value in result["labels"] if value != -100]
        self.assertEqual(supervised[-3:], [3, 14, 2])

    def test_training_target_deduplicates_matching_end_and_eos(self):
        self.tokenizer.eos_token_id = 3
        result = encode_example(self.tokenizer, self.messages, 120, 3)
        supervised = [value for value in result["labels"] if value != -100]
        self.assertEqual(supervised[-2:], [3, 14])

    def test_assistant_target_stop_ids_match_generation_stop_ids(self):
        self.assertEqual(assistant_target_stop_token_ids(self.tokenizer), [3, 2])

    def test_chat_template_is_rendered_then_tokenized_without_specials(self):
        tokenizer = ChatTemplateTokenizer()
        result = encode_example(tokenizer, self.messages, 120, 3)
        rendered_prompt = (
            "<|system|>\\nSYSTEM RULES\\n<|end|>\\n"
            "<|user|>\\nUSER REQUEST\\n<|end|>\\n"
            "<|assistant|>\\n"
        )
        rendered_full = (
            "<|system|>\\nSYSTEM RULES\\n<|end|>\\n"
            "<|user|>\\nUSER REQUEST\\n<|end|>\\n"
            '<|assistant|>\\n{"task":"record_baseline"}\\n<|end|>\\n'
        )
        expected_prompt_ids = tokenizer(rendered_prompt, add_special_tokens=False)["input_ids"]
        expected_full_ids = tokenizer(rendered_full, add_special_tokens=False)["input_ids"] + [2]
        self.assertEqual(tokenizer.template_calls, [(False, True), (False, False)])
        self.assertEqual(tokenizer.tokenize_special_flags[:2], [False, False])
        self.assertEqual(result["input_ids"][:len(expected_full_ids)], expected_full_ids)
        self.assertEqual(result["labels"][:len(expected_prompt_ids)], [-100] * len(expected_prompt_ids))
        self.assertEqual(
            result["labels"][len(expected_prompt_ids):len(expected_full_ids)],
            expected_full_ids[len(expected_prompt_ids):],
        )

    def test_shared_prompt_tokenizer_disables_special_tokens_and_truncation(self):
        tokenizer = ChatTemplateTokenizer()
        encoded = tokenize_prompt(tokenizer, self.messages[:-1], return_tensors="pt")
        self.assertTrue(encoded["input_ids"])
        self.assertEqual(tokenizer.template_calls, [(False, True)])
        self.assertEqual(tokenizer.call_options, [{
            "add_special_tokens": False,
            "truncation": False,
            "return_tensors": "pt",
        }])

    def test_missing_chat_template_fails_closed(self):
        tokenizer = TinyTokenizer()
        tokenizer.chat_template = None
        with self.assertRaisesRegex(ValueError, "no chat_template"):
            tokenize_prompt(tokenizer, self.messages[:-1])

    def test_long_prompt_is_rejected_not_truncated(self):
        with self.assertRaisesRegex(ValueError, "rather than truncating"):
            encode_example(self.tokenizer, self.messages, 10, 3)

    def test_missing_pad_id_is_rejected(self):
        self.tokenizer.pad_token_id = None
        with self.assertRaisesRegex(ValueError, "pad_token_id"):
            encode_example(self.tokenizer, self.messages, 100, 3)

    def test_special_end_token_is_preferred(self):
        self.assertEqual(assistant_end_token_id(self.tokenizer), 3)

    def test_model_tokenizer_compatibility_accepts_in_range_ids(self):
        tokenizer = TinyTokenizer()
        tokenizer.get_vocab = lambda: {"<|end|>": 3, "highest": 9}
        tokenizer.pad_token_id = 0
        model = FakeModel(10)
        self.assertEqual(validate_model_tokenizer_compatibility(tokenizer, model), {
            "input_embeddings": 10, "output_vocabulary": 10
        })
        self.assertEqual(model.config.pad_token_id, 0)

    def test_model_tokenizer_compatibility_rejects_out_of_range_vocab_id(self):
        tokenizer = TinyTokenizer()
        tokenizer.get_vocab = lambda: {"<|end|>": 3, "added_token": 10}
        with self.assertRaisesRegex(ValueError, "exceeds model input embedding range"):
            validate_model_tokenizer_compatibility(tokenizer, FakeModel(10))

    def test_model_tokenizer_compatibility_rejects_out_of_range_pad_id(self):
        tokenizer = TinyTokenizer()
        tokenizer.pad_token_id = 10
        with self.assertRaisesRegex(ValueError, "pad_token_id"):
            validate_model_tokenizer_compatibility(tokenizer, FakeModel(10))

    def test_model_tokenizer_compatibility_rejects_smaller_output_head(self):
        tokenizer = TinyTokenizer()
        tokenizer.get_vocab = lambda: {"<|end|>": 9}
        model = FakeModel(10)
        model.get_output_embeddings = lambda: SimpleNamespace(out_features=9)
        with self.assertRaisesRegex(ValueError, "output vocabulary range"):
            validate_model_tokenizer_compatibility(tokenizer, model)

    def test_model_tokenizer_compatibility_requires_output_head_dimensions(self):
        tokenizer = TinyTokenizer()
        model = FakeModel(10)
        model.get_output_embeddings = lambda: None
        with self.assertRaisesRegex(ValueError, "output embedding size is unavailable"):
            validate_model_tokenizer_compatibility(tokenizer, model)

    def test_generation_stop_ids_include_distinct_assistant_end_and_eos(self):
        tokenizer = TinyTokenizer()
        tokenizer.eos_token_id = 2
        self.assertEqual(generation_stop_token_ids(tokenizer), [3, 2])

    def test_generation_stop_ids_deduplicate_matching_end_and_eos(self):
        tokenizer = TinyTokenizer()
        tokenizer.eos_token_id = 3
        self.assertEqual(generation_stop_token_ids(tokenizer), [3])

    def test_generation_stop_ids_reject_invalid_eos(self):
        tokenizer = TinyTokenizer()
        tokenizer.eos_token_id = True
        with self.assertRaisesRegex(ValueError, "non-negative integers"):
            generation_stop_token_ids(tokenizer)

    def test_model_tokenizer_compatibility_rejects_out_of_range_eos(self):
        tokenizer = TinyTokenizer()
        tokenizer.eos_token_id = 10
        with self.assertRaisesRegex(ValueError, "eos_token_id"):
            validate_model_tokenizer_compatibility(tokenizer, FakeModel(10))

    def test_model_context_limit_reads_top_level_config(self):
        self.assertEqual(model_context_limit(SimpleNamespace(max_position_embeddings=4096)), 4096)

    def test_model_context_limit_prefers_nested_text_config(self):
        config = SimpleNamespace(
            max_position_embeddings=8192,
            text_config=SimpleNamespace(n_positions=2048),
        )
        self.assertEqual(model_context_limit(config), 2048)

    def test_model_context_limit_uses_get_text_config(self):
        text_config = SimpleNamespace(max_position_embeddings=3072)
        config = SimpleNamespace(get_text_config=lambda: text_config)
        self.assertEqual(model_context_limit(config), 3072)

    def test_model_context_limit_ignores_invalid_sentinels(self):
        config = SimpleNamespace(
            max_position_embeddings=10**30,
            n_positions=True,
            text_config=None,
        )
        self.assertIsNone(model_context_limit(config))

    def test_boolean_max_length_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_length"):
            encode_example(self.tokenizer, self.messages, True, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
