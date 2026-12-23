"""Build the text the model reads before answering."""

from .models import FunctionDefinition


def build_prompt(functions: list[FunctionDefinition], question: str) -> str:
    """Build the text the model reads before answering."""
    lines: list[str] = [
        "You are a function calling assistant. "
        "Pick the right function and its arguments.",
        "",
        "Available functions:",
    ]
    for func in functions:
        pieces: list[str] = []
        for name, spec in func.parameters.items():
            pieces.append(f"{name}: {spec.type}")
        params = ", ".join(pieces)
        lines.append(f"{func.name}({params}): {func.description}")
    lines.append("")
    lines.append(f"Question: {question}")
    lines.append('Answer: {"name": "')
    return "\n".join(lines)
