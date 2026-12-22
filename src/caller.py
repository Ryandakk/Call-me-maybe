from typing import Any

from llm_sdk import Small_LLM_Model
import json
from .decoder import choose_option, generate_number, generate_string
from .models import FunctionCallResult, FunctionDefinition
from .prompt import build_prompt
from .vocabulary import Vocabulary

def encode(model: Small_LLM_Model, text: str) -> list[int]:
    ids: list[int] = model.encode(text)[0].tolist()
    return ids

def generate_call(model: Small_LLM_Model, vocab: Vocabulary, functions: list[FunctionDefinition], question: str) -> FunctionCallResult:
    text = build_prompt(functions, question)
    names = [func.name for func in functions]
    name = choose_option(model, vocab, encode(model, text), names, '"')

    by_name = {func.name: func for func in functions}
    func = by_name[name]
    text += name + '", "parameters : {'

    for func in functions:
        if func == name:
            chosen = func
    parameters: dict{str, Any} = {}
    param_names = list(func.parameters.keys())

    for param_name, spec in chosen.parameters.items:
        if param_name == param_names[-1]:
            end_char = "}"
        else:
            end_char = ","
        text += f'"{param_name}":'
        if spec.type == "string":
            value = generate_string(model, vocab, encode(model, text + '"'))
        elif spec.type == "boolean":
            answer = choose_option(model, vocab, encode(model, text), ["true", "false"], end_char)
            value = answer == "true"
        else:
            value = generate_number(model, vocab, encode(model, text), end_char)
            if spec.type == "integer":
                value = int(value)

        parameters[param_name] = value
        text += json.dumps(value) + ", "

    return FunctionCallResult(prompt=question, name=name, parameters=parameters)
