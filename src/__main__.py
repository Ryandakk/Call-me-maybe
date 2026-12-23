"""Entry point: run with `uv run python -m src`."""

import argparse
import sys

from llm_sdk import Small_LLM_Model

from .caller import generate_call
from .file_io import load_functions, load_prompts, save_results
from .models import FunctionCallResult
from .vocabulary import load_vocabulary


def main() -> None:
    """Read the inputs, run every prompt, and save the results."""
    parser = argparse.ArgumentParser(
        description="Turn natural language questions into function calls."
    )
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json",)
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json",)
    parser.add_argument("--output",
                        default="data/output/function_calls.json",)
    args = parser.parse_args()
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
        if len(functions) == 0:
            raise ValueError("The functions file contains no functions")
        print("Loading Model...")
        model = Small_LLM_Model()
        vocab = load_vocabulary(model.get_path_to_vocab_file())
        results: list[FunctionCallResult] = []
        for item in prompts:
            print(f"Processing {item.prompt}")
            try:
                result = generate_call(model, vocab, functions, item.prompt)
                results.append(result)
            except ValueError as e:
                print(f"Skipped, could not process this prompt: {e}")
        save_results(args.output, results)
        print(f"Done. {len(results)} results written to {args.output}")
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error : {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
