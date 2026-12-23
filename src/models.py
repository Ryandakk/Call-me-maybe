"""Pydantic models describing the input and output data."""

from typing import Any, Literal
from pydantic import BaseModel

jsontype = Literal["number", "integer", "string", "boolean"]


class Typespec(BaseModel):
    """A type description, like {"type": "number"}."""
    type: jsontype


class FunctionDefinition(BaseModel):
    """One function the model is allowed to call."""
    name: str
    description: str
    parameters: dict[str, Typespec]
    returns: Typespec


class PromptItem(BaseModel):
    """One user request from the input file."""
    prompt: str


class FunctionCallResult(BaseModel):
    """One function call written to the output file."""
    prompt: str
    name: str
    parameters: dict[str, Any]
