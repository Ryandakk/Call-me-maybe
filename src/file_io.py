"""Read the input JSON files and write the output file."""

from .models import FunctionDefinition, PromptItem, FunctionCallResult
import json
from pydantic import TypeAdapter, ValidationError
import os


def load_functions(path: str) -> list[FunctionDefinition]:
    """Read and validate the functions definition file."""
    try:
        with open(path, encoding="utf-8") as file:
            jsondata = json.load(file)
        adapter = TypeAdapter(list[FunctionDefinition])
        jsondata = adapter.validate_python(jsondata)
        return jsondata
    except (FileNotFoundError, json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"Could not load {path}: {e}")


def load_prompts(path: str) -> list[PromptItem]:
    """Read and validate the prompts file."""
    try:
        with open(path, encoding="utf-8") as file:
            jsondata = json.load(file)
        jsondata = TypeAdapter(list[PromptItem]).validate_python(jsondata)
        return jsondata
    except (FileNotFoundError, json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"could not load {path}: {e}")


def save_results(path: str, results: list[FunctionCallResult]) -> None:
    """Write all function calls to the output JSON file."""
    data = []
    for result in results:
        result_as_dict = result.model_dump()
        data.append(result_as_dict)
    folder = os.path.dirname(path)
    try:
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
    except OSError as e:
        raise ValueError(f"Could not write {path}: {e}")
