from pathlib import Path

"""Dependency-light assistant-only causal-LM tokenization helpers."""


def model_revision_required(model_id):
    """Remote model IDs require immutable revisions; local checkpoint dirs are self-contained."""
    return not Path(model_id).is_dir()


def model_context_limit(model_or_config):
    """Resolve a conservative text context limit across common HF config layouts."""
    config = getattr(model_or_config, "config", model_or_config)
    if config is None:
        return None

    candidates = []
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        try:
            text_config = get_text_config()
        except (TypeError, ValueError, AttributeError):
            text_config = None
        if text_config is not None:
            candidates.append(text_config)
    for attribute in ("text_config", "language_config", "decoder_config"):
        nested = getattr(config, attribute, None)
        if nested is not None:
            candidates.append(nested)
    candidates.append(config)

    context_fields = (
        "max_position_embeddings",
        "n_positions",
        "max_seq_len",
        "max_sequence_length",
        "seq_length",
        "context_length",
    )
    for candidate in candidates:
        for field in context_fields:
            value = getattr(candidate, field, None)
            if (isinstance(value, int) and not isinstance(value, bool)
                    and 0 < value < 1_000_000_000):
                return value
    return None


def assistant_end_token_id(tokenizer):
    vocab = tokenizer.get_vocab()
    if "<|end|>" in vocab:
        return vocab["<|end|>"]
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has neither <|end|> nor eos_token_id")
    return tokenizer.eos_token_id


def generation_stop_token_ids(tokenizer):
    """Return all distinct assistant-turn/EOS stop IDs for causal generation."""
    candidates = []
    assistant_end = assistant_end_token_id(tokenizer)
    if assistant_end is not None:
        candidates.append(assistant_end)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        candidates.append(eos_id)
    stop_ids = []
    for token_id in candidates:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("generation stop token IDs must be non-negative integers")
        if token_id not in stop_ids:
            stop_ids.append(token_id)
    if not stop_ids:
        raise ValueError("Tokenizer has no assistant-end or EOS token ID")
    return stop_ids


def assistant_target_stop_token_ids(tokenizer):
    """Return assistant-turn marker then EOS, without duplicate supervision."""
    return generation_stop_token_ids(tokenizer)


def _embedding_vocab_size(module):
    """Read vocabulary dimension from Embedding or Linear-like modules."""
    if module is None:
        return None
    for attribute in ("num_embeddings", "out_features"):
        value = getattr(module, attribute, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    weight = getattr(module, "weight", None)
    shape = getattr(weight, "shape", None)
    if shape is not None and len(shape) >= 1:
        value = shape[0]
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def validate_model_tokenizer_compatibility(tokenizer, model):
    """Fail before training/generation if tokenizer IDs exceed input or output vocab."""
    get_embeddings = getattr(model, "get_input_embeddings", None)
    input_count = _embedding_vocab_size(get_embeddings() if callable(get_embeddings) else None)
    if input_count is None:
        raise ValueError("model input embedding size is unavailable; cannot validate tokenizer IDs")
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    output_count = _embedding_vocab_size(
        get_output_embeddings() if callable(get_output_embeddings) else None
    )
    if output_count is None:
        raise ValueError("model output embedding size is unavailable; cannot validate tokenizer IDs")

    vocab = tokenizer.get_vocab()
    token_ids = list(vocab.values()) if isinstance(vocab, dict) else []
    if not token_ids or any(
        isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0
        for token_id in token_ids
    ):
        raise ValueError("tokenizer vocabulary must expose non-negative integer token IDs")
    maximum_token_id = max(token_ids)
    if maximum_token_id >= input_count:
        raise ValueError(
            f"tokenizer token ID {maximum_token_id} exceeds model input embedding range "
            f"0..{input_count - 1}; resize embeddings deliberately or use a compatible base model"
        )
    if maximum_token_id >= output_count:
        raise ValueError(
            f"tokenizer token ID {maximum_token_id} exceeds model output vocabulary range "
            f"0..{output_count - 1}; resize the language-model head deliberately or use a compatible base model"
        )

    special_ids = [
        ("pad_token_id", getattr(tokenizer, "pad_token_id", None)),
        ("assistant_end_token_id", assistant_end_token_id(tokenizer)),
    ]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        special_ids.append(("eos_token_id", eos_id))
    for name, token_id in special_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or not 0 <= token_id < input_count or token_id >= output_count:
            raise ValueError(f"{name} is outside model input embedding range")
    if hasattr(model, "config"):
        model.config.pad_token_id = tokenizer.pad_token_id
    return {"input_embeddings": input_count, "output_vocabulary": output_count}


def render_prompt(tokenizer, prompt_messages):
    """Render the canonical prompt text shared by SFT training and evaluation."""
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        if not isinstance(rendered, str) or not rendered:
            raise ValueError("chat template must render a non-empty prompt string")
        return rendered
    raise ValueError(
        "tokenizer has no chat_template; refusing to invent an unverified conversation format"
    )


def tokenize_prompt(tokenizer, prompt_messages, return_tensors=None):
    """Tokenize rendered prompt text without adding duplicate special tokens."""
    kwargs = {"add_special_tokens": False, "truncation": False}
    if return_tensors is not None:
        kwargs["return_tensors"] = return_tensors
    return tokenizer(render_prompt(tokenizer, prompt_messages), **kwargs)


def render_prompt_ids(tokenizer, prompt_messages):
    """Return prompt IDs using the same text-first boundary as generation evaluation.

    Some tokenizer backends return an unexpected BatchEncoding from
    apply_chat_template(tokenize=True). The text-first path avoids that API
    discrepancy and prevents silently duplicating BOS/EOS markers.
    """
    prompt_ids = tokenize_prompt(tokenizer, prompt_messages)["input_ids"]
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
    # Render the complete conversation with the same chat template used by
    # generation. Tokenizing the assistant text separately can omit template
    # separators (for example the newline after <|end|>) and shift supervision.
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    if not isinstance(full_text, str) or not full_text:
        raise ValueError("chat template must render a non-empty complete conversation")
    full_ids = tokenizer(
        full_text, add_special_tokens=False, truncation=False
    )["input_ids"]
    if not isinstance(full_ids, list) or not full_ids:
        raise ValueError("complete conversation tokenization must return a non-empty list")
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "complete chat-template tokenization does not preserve the generation prompt prefix"
        )
    answer_ids = full_ids[len(prompt_ids):]
    if not answer_ids:
        raise ValueError("assistant target tokenized to an empty sequence")
    if end_token_id not in answer_ids:
        raise ValueError("complete chat template does not include the configured assistant end token")
    # The template already supplies the assistant-end marker and its trailing
    # separator. Preserve distinct final EOS supervision without duplicating
    # it when EOS and assistant-end share one token ID.
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and eos_id != end_token_id and answer_ids[-1] != eos_id:
        answer_ids.append(eos_id)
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


def validate_resolved_model_revision(model, requested_revision):
    """Fail closed when a pinned remote model does not resolve to that exact commit."""
    resolved = getattr(getattr(model, "config", None), "_commit_hash", None)
    if requested_revision is not None:
        if not isinstance(requested_revision, str) or not requested_revision.strip():
            raise ValueError("requested model revision must be a non-empty immutable revision")
        if resolved != requested_revision:
            raise ValueError(
                f"resolved model revision mismatch: requested {requested_revision!r}, got {resolved!r}"
            )
    return resolved
