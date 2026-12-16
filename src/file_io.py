from .models import FunctionDefinition, PromptItem
import json
from pydantic import TypeAdapter, ValidationError

def load_functions(path: str) -> list[FunctionDefinition]:
    try:
        with open(path) as file:
            jsondata = json.load(file)
        jsondata= TypeAdapter(list[FunctionDefinition]).validate_python(jsondata)
        return jsondata
    except (FileNotFoundError, json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"Could not load {path}: {e}")

def load_prompts(path: str) -> list[PromptItem]:
    try:
        with open(path) as file:
            jsondata = json.load(file)
        jsondata = TypeAdapter(list[PromptItem]).validate_python(jsondata)
        return jsondata
    except (FileNotFoundError, json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"could not load {path}: {e}")