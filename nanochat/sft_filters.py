"""
Selection filters for SFT sources, used through the `filter` hook of scripts/prepare_data.py, e.g.
    "gsm8k_short": {"registry": "gsm8k", "filter": "nanochat.sft_filters:gsm8k_short"}

A filter is called as filter(document, record) -> bool and only decides whether a catalog conversation is kept.
It never changes text (course rule: no synthetic data). Both filters are rule-based, so their data_flops is 0.
For SFT sources, `document` and `record` are the same conversation {"messages": [user, assistant]}.

The module lives in the nanochat package so that cluster jobs and the replay runner, which link `nanochat/`
into their working directory, can import it without extra setup.
"""

import ast
import re
import sys

# Same final-answer pattern as tasks/gsm8k.py.
GSM_FINAL_ANSWER = re.compile(r"#### (\-?[0-9\.\,]+)")
# A fenced code block in a Magicoder solution; the language tag is optional.
CODE_BLOCK = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)

GSM_MAX_CALCULATOR_CALLS = 2
GSM_MAX_SOLUTION_LINES = 4  # non-empty lines before the "####" line
CODE_MAX_LINES = 30


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").strip())
    except ValueError:
        return None


def gsm8k_short(document: dict, record: dict) -> bool:
    """
    Keep GSM8K solutions that call the calculator once or twice, give the last calculator result as the final
    answer, and are at most four lines long.

    Target behaviour for the arithmetic subset ("What is 90 times 37?"): call the calculator, write "#### <result>"
    and stop, instead of adding steps after the correct value has been computed.
    """
    parts = document["messages"][-1]["content"]  # GSM8K assistant turn: list of text/python/python_output parts
    outputs = [part["text"] for part in parts if part["type"] == "python_output"]
    if not 1 <= len(outputs) <= GSM_MAX_CALCULATOR_CALLS:
        return False
    text = "".join(part["text"] for part in parts if part["type"] == "text")
    final = GSM_FINAL_ANSWER.search(text)
    if final is None:
        return False
    last_output, answer = _number(outputs[-1]), _number(final.group(1))
    if last_output is None or answer is None or last_output != answer:
        return False
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("####")]
    return len(lines) <= GSM_MAX_SOLUTION_LINES


def _standard_library_only(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or node.module is None:  # relative import: depends on a surrounding project
                return False
            modules = [node.module]
        else:
            continue
        if any(module.split(".")[0] not in sys.stdlib_module_names for module in modules):
            return False
    return True


def magicoder_short(document: dict, record: dict) -> bool:
    """
    Keep Magicoder solutions whose code looks like one short, self-contained Python function: the shape of an MBPP
    answer. Used by exploration arm C only (configs/data/p2_sft_filters.json), not by the submitted recipe.

    The checks, as implemented: exactly one fenced block matched by CODE_BLOCK (fences of other languages are not
    counted); it parses and has at most 30 lines; no class anywhere; only standard-library imports; at top level only
    imports, assignments without calls (no example calls such as `result = solve(3)`) and exactly one function; the
    function's first positional argument in args.args is not self/cls; and a `return <value>` occurs somewhere inside
    it (possibly in a nested function). This is a heuristic: it does not prove that the outer function returns a
    value or runs in isolation.
    """
    solution = document["messages"][-1]["content"]  # Magicoder assistant turn: one string
    blocks = CODE_BLOCK.findall(solution)
    if len(blocks) != 1:
        return False
    code = blocks[0]
    if len(code.strip().splitlines()) > CODE_MAX_LINES:
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):  # ValueError: source with null bytes
        return False
    allowed_top_level = (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef)
    if not all(isinstance(node, allowed_top_level) for node in tree.body):
        return False
    assignments = [node for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))]
    if any(isinstance(inner, ast.Call) for node in assignments for inner in ast.walk(node)):
        return False  # e.g. `result = solve(3)`: an example call, not a constant
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1:
        return False
    if any(isinstance(node, ast.ClassDef) for node in ast.walk(tree)):
        return False
    arguments = functions[0].args.args
    if arguments and arguments[0].arg in ("self", "cls"):
        return False
    if not any(isinstance(node, ast.Return) and node.value is not None for node in ast.walk(functions[0])):
        return False
    return _standard_library_only(tree)
