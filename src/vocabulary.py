"""Load the model's vocabulary file."""

from pydantic import BaseModel
import json


class Vocabulary(BaseModel):
    """Maps token IDs to their text and back."""
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]


def load_vocabulary(path: str) -> Vocabulary:
    """Read the vocab file and build both lookup tables."""
    try:
        with open(path, encoding="utf-8") as file:
            vocabdata = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise ValueError(f"Could not load vocabulary file {path}: {e}")

    token_to_id: dict[str, int] = {}
    id_to_token: dict[int, str] = {}
    for raw_text, token_id in vocabdata.items():
        text = raw_text.replace("Ġ", " ").replace("Ċ", "\n")
        token_to_id[text] = token_id
        id_to_token[token_id] = text
    return Vocabulary(token_to_id=token_to_id, id_to_token=id_to_token)
