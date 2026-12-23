"""Constrained decoding: the model may only choose valid tokens."""

from .vocabulary import Vocabulary
from llm_sdk import Small_LLM_Model


def choose_option(
    model: Small_LLM_Model,
    vocab: Vocabulary,
    prompt_ids: list[int],
    options: list[str],
    end_char: str,
) -> str:
    """Let the model pick one of the options, ending with end_char."""
    targets = [option + end_char for option in options]
    generated = ""
    ids = list(prompt_ids)

    while not generated.endswith(end_char):
        logits = model.get_logits_from_input_ids(ids)
        masked = [float("-inf")] * len(logits)
        allowed_ids: list[int] = []
        for token_id, token in vocab.id_to_token.items():
            if token == "":
                continue
            if any(t.startswith(generated + token) for t in targets):
                allowed_ids.append(token_id)
        if not allowed_ids:
            raise ValueError("No tokens were found for the function name")
        for token_id in allowed_ids:
            masked[token_id] = logits[token_id]
        best_id = masked.index(max(masked))
        ids.append(best_id)
        generated += vocab.id_to_token[best_id]
    return generated[:-1]


def generate_number(
    model: Small_LLM_Model,
    vocab: Vocabulary,
    prompt_ids: list[int],
    end_char: str,
) -> float:
    """Let the model write a number, then stop at end_char."""
    generated = ""
    ids = list(prompt_ids)
    for _ in range(20):
        logits = model.get_logits_from_input_ids(ids)
        allowed_ids: list[int] = []
        has_digit = any(c.isdigit() for c in generated)
        for token_id, token in vocab.id_to_token.items():
            if token == "":
                continue
            if is_number_start(generated + token):
                allowed_ids.append(token_id)
            elif token == end_char and has_digit:
                allowed_ids.append(token_id)
        if not allowed_ids:
            raise ValueError("No valid token found for the number")
        masked = [float("-inf")] * len(logits)
        for token_id in allowed_ids:
            masked[token_id] = logits[token_id]
        best_id = masked.index(max(masked))
        token = vocab.id_to_token[best_id]
        if token == end_char:
            break
        ids.append(best_id)
        generated += token
    try:
        return float(generated)
    except ValueError:
        raise ValueError(f"Model produced an invalid number: {generated!r}")


def is_number_start(text: str) -> bool:
    """Check that text could still grow into a valid number."""
    for char in text:
        if char not in "0123456789-.":
            return False
    if text.count(".") > 1:
        return False
    if "-" in text[1:]:
        return False
    return True


def generate_string(
    model: Small_LLM_Model,
    vocab: Vocabulary,
    prompt_ids: list[int],
) -> str:
    """Let the model write a string, then stop at the closing quote."""
    ids = list(prompt_ids)
    generated: str = ""

    for _ in range(50):
        logits = model.get_logits_from_input_ids(ids)
        allowed_ids: list[int] = []
        for token_id, token in vocab.id_to_token.items():
            if token == "":
                continue
            if token == '"' or '"' not in token:
                allowed_ids.append(token_id)
        if not allowed_ids:
            raise ValueError("No tokens were found for the function name")
        masked: list[float] = [float("-inf")] * len(logits)
        for token_id in allowed_ids:
            masked[token_id] = logits[token_id]
        best_id = masked.index(max(masked))
        ids.append(best_id)
        token = vocab.id_to_token[best_id]
        if token == '"':
            break
        generated += token
    return generated
