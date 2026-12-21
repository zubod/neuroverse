"""Dependency-light assistant-only causal-LM tokenization helpers."""


def assistant_end_token_id(tokenizer):
    vocab = tokenizer.get_vocab()
    if "<|end|>" in vocab:
        return vocab["<|end|>"]
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has neither <|end|> nor eos_token_id")
    return tokenizer.eos_token_id


def render_prompt_ids(tokenizer, prompt_messages):
    """Render the chat template to text, then tokenize without duplicate specials.

    Some tokenizer backends return an unexpected BatchEncoding from
    apply_chat_template(tokenize=True). The text-first path also makes the
    tokenization boundary explicit and avoids silently duplicating BOS/EOS.
    """
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        if not isinstance(rendered, str) or not rendered:
            raise ValueError("chat template must render a non-empty prompt string")
    else:
        rendered = "\n".join(
            f"<|{message['role']}|>\n{message['content']}"
            for message in prompt_messages
        ) + "\n<|assistant|>\n"
    encoded = tokenizer(rendered, add_special_tokens=False)
    prompt_ids = encoded["input_ids"]
    if not isinstance(prompt_ids, list) or not prompt_ids:
        raise ValueError("prompt tokenization must return a non-empty list of token IDs")
    return prompt_ids


def encode_example(tokenizer, messages, max_length, end_token_id):
    """Encode the complete prompt and assistant target without truncating instructions."""
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if len(messages) != 3 or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        raise ValueError("expected exactly system/user/assistant messages")
    prompt_messages = messages[:-1]
    answer = messages[-1]["content"]
    if not isinstance(answer, str) or not answer:
        raise ValueError("assistant target must be non-empty text")

    prompt_ids = render_prompt_ids(tokenizer, prompt_messages)
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if not isinstance(answer_ids, list) or not answer_ids:
        raise ValueError("assistant target tokenized to an empty sequence")
    answer_ids = answer_ids + [end_token_id]
    if len(prompt_ids) + len(answer_ids) > max_length:
        raise ValueError(
            "complete prompt and assistant target exceed max_length; "
            "increase --max-length rather than truncating system or user instructions"
        )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("tokenizer.pad_token_id must be configured before encoding")

    input_ids = prompt_ids + answer_ids
    labels = ([-100] * len(prompt_ids)) + answer_ids[:]
    attention_mask = [1] * len(input_ids)
    pad_count = max_length - len(input_ids)
    input_ids += [pad_id] * pad_count
    labels += [-100] * pad_count
    attention_mask += [0] * pad_count
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
