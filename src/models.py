from typing import Any, Literal
from pydantic import BaseModel

jsontype = Literal["number", "integer", "string", "boolean"]

class Typespec(BaseModel):
    type: jsontype


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Typespec]
    returns: Typespec

class PromptItem(BaseModel):
    prompt: str

class FunctionCallResult(BaseModel):
    prompt: str
    name: str
    parameters: dict[str, Any]