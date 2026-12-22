from .models import FunctionDefinition, PromptItem, FunctionCallResult
import json
from pydantic import TypeAdapter, ValidationError
import os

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

def save_results(path: str, results: list[FunctionCallResult]) -> None:
    data = []
    for result in results:
        result_as_dict = result.model_dump()
        data.append(result_as_dict)
    folder= os.path.dirname(path)
    try:
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
    except OSError as e:
        raise ValueError(f"Could not write {path}: {e}")