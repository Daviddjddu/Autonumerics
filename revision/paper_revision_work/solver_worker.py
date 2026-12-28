"""Run a public-only solver request in a spawned numerical worker."""

import json
from pathlib import Path
import sys

from autonumerics_v2.compat_v1_runtime import execution
from autonumerics_v2.compat_v1_runtime.execution import execute_generated_solver

# Revision protocol (same for every arm): the standard-library math module and scipy.special are allowed,
# matching the V1 submission, which had no import whitelist and whose formulator emits scipy.special forms.
# File, network, process and dynamic-code restrictions are unchanged.
execution._ALLOWED_IMPORT_ROOTS = set(execution._ALLOWED_IMPORT_ROOTS) | {"math"}
execution._ALLOWED_SCIPY_MODULES = set(execution._ALLOWED_SCIPY_MODULES) | {"scipy.special"}
_validate = execution.validate_generated_source


def _validate_with_scipy_special(source):
    """Accept `from scipy import special` (and mixed with sparse); every other rule is the V2 validator's."""
    import ast
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Let the V2 validator report it as GeneratedCodePolicyError (a ValueError), i.e. a failed execution,
        # instead of crashing the worker (which the runner would misread as an infrastructure error).
        return _validate(source)
    kept = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module == "scipy" and node.level == 0
        and {alias.name for alias in node.names} <= {"sparse", "special"})]
    if len(kept) != len(tree.body) and "solve_pde" in source:
        tree.body = kept
        source = ast.unparse(tree)
    _validate(source)


execution.validate_generated_source = _validate_with_scipy_special

_strip = execution.strip_evaluator_only_solution_data
_NULL = "__revision_null_list_item__"


def _encode_nulls(value):
    if isinstance(value, dict):
        return {key: _encode_nulls(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_NULL if item is None else _encode_nulls(item) for item in value]
    return value


def _decode_nulls(value):
    if isinstance(value, dict):
        return {key: _decode_nulls(item) for key, item in value.items()}
    if isinstance(value, list):
        return [None if item == _NULL else _decode_nulls(item) for item in value]
    return value


def _strip_keeping_null_list_items(value):
    """The V2 sanitizer drops every None from lists, so a moving-boundary bound such as [0, null] (Stefan) was
    misread as unsanitized and every single-agent/one-shot Stefan execution was refused. Keep literal nulls; the
    oracle-key and solution-text rules are unchanged."""
    return _decode_nulls(_strip(_encode_nulls(value)))


execution.strip_evaluator_only_solution_data = _strip_keeping_null_list_items


def main():
    request = json.loads(Path("request.json").read_text())
    try:
        result = execute_generated_solver(
            Path("solver.py").read_text(), request["spec"], request["plan"],
            Path("solver_output.npz").resolve(), timeout_seconds=request["timeout"],
            required_final_time=request["target_time"],
        ).to_dict()
    except (TypeError, ValueError) as error:
        result = {"status": "failed", "error": str(error), "runtime_seconds": 0}
    Path("execution.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
