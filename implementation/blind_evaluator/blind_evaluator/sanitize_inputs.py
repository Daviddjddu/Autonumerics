"""Strict whitelist sanitation and leakage detection for Blind Evaluator input."""

from __future__ import annotations

import json
import re
import ast
from typing import Any

PROHIBITED_TOKENS = (
    "analytic_solution",
    "analytical_solution",
    "exact_solution",
    "reference_solution",
    "ground_truth",
    "exact_error",
    "reference_error",
    "relative_exact_error",
    "oracle_error",
    "oracle_rank",
    "true_rank",
    "best_candidate",
    "best_plan",
    "selected_by_old_evaluator",
    "passed_accuracy",
    "failed_accuracy",
    "accuracy_pass",
    "benchmark_pass",
    "target_error",
    "known_answer",
    "l2_error",
    "max_error",
    "exact solution",
    "analytical solution",
    "reference solution",
    "ground truth",
    "exact error",
    "reference error",
    "oracle rank",
    "best plan",
    "best candidate",
    "selected by old evaluator",
    "passed accuracy",
    "failed accuracy",
    "benchmark pass",
    "target error",
    "known answer",
    "l2 error",
    "relative l2",
)
_TOKEN_PATTERN = re.compile("|".join(re.escape(token) for token in PROHIBITED_TOKENS), re.IGNORECASE)

PDE_FIELDS = (
    "id",
    "governing_equation",
    "domain",
    "boundary_conditions",
    "initial_condition",
    "source_terms",
    "parameters",
    "t_span",
    "final_time",
    "dimension",
    "spatial_dimension",
    "spatial_variables",
    "time_variable",
    "time_dependent",
    "equation_type",
    "family",
)


def _deep_copy_json(value: Any) -> Any:
    return json.loads(json.dumps(value))


def find_prohibited_tokens(value: Any, *, location: str = "$") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_location = f"{location}.{key}"
            if _TOKEN_PATTERN.search(str(key)):
                findings.append(key_location)
            findings.extend(find_prohibited_tokens(child, location=key_location))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(find_prohibited_tokens(child, location=f"{location}[{index}]"))
    elif isinstance(value, str) and _TOKEN_PATTERN.search(value):
        findings.append(location)
    return findings


def assert_no_oracle_leakage(value: Any, *, label: str) -> None:
    findings = find_prohibited_tokens(value)
    if findings:
        raise ValueError(f"Oracle leakage in {label}: {findings[:10]}")


def assert_no_oracle_code_access(source: str, *, label: str) -> None:
    """Reject executable oracle-data access without treating comments as access."""

    tree = ast.parse(source)
    findings: list[str] = []

    def prohibited_string(value: object) -> bool:
        return isinstance(value, str) and bool(_TOKEN_PATTERN.search(value))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            if any(prohibited_string(module) for module in modules):
                findings.append(f"import at line {node.lineno}")
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if prohibited_string(node.slice.value):
                findings.append(f"subscript access at line {node.lineno}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
                key = node.args[0]
                if isinstance(key, ast.Constant) and prohibited_string(key.value):
                    findings.append(f"dict get access at line {node.lineno}")
            elif isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
                key = node.args[1]
                if isinstance(key, ast.Constant) and prohibited_string(key.value):
                    findings.append(f"getattr access at line {node.lineno}")
            elif isinstance(node.func, ast.Name) and node.func.id == "open" and node.args:
                path = node.args[0]
                if isinstance(path, ast.Constant) and prohibited_string(path.value):
                    findings.append(f"file access at line {node.lineno}")
    if findings:
        raise ValueError(f"Oracle access in {label}: {findings[:10]}")


def sanitize_pde_spec(pde_spec: dict[str, Any]) -> dict[str, Any]:
    limitations: list[str] = []

    def redact(value: Any, path: str) -> Any:
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            for key, child in value.items():
                child_path = f"{path}.{key}"
                if _TOKEN_PATTERN.search(str(key)):
                    limitations.append(f"withheld PDE field under {path}")
                    continue
                result[key] = redact(child, child_path)
            return result
        if isinstance(value, list):
            return [redact(child, f"{path}[]") for child in value]
        if isinstance(value, str) and _TOKEN_PATTERN.search(value):
            limitations.append(f"withheld PDE value at {path}")
            return "<withheld_value>"
        return _deep_copy_json(value)

    safe = {field: redact(pde_spec[field], field) for field in PDE_FIELDS if field in pde_spec}
    if limitations:
        safe["blind_input_limitations"] = sorted(set(limitations))
    assert_no_oracle_leakage(safe, label="sanitized PDE specification")
    return safe


def sanitize_plan(plan: dict[str, Any]) -> dict[str, Any]:
    safe = {
        "description": plan.get("description"),
        "literature_reference": plan.get("literature_reference"),
        "spatial_discretization": _deep_copy_json(plan.get("spatial_discretization", {})),
        "time_stepping": _deep_copy_json(plan.get("time_stepping", {})),
    }
    assert_no_oracle_leakage(safe, label="sanitized plan")
    return safe


def sanitize_error_category(error: Any) -> str | None:
    if not error:
        return None
    text = str(error).lower()
    if "timeout" in text:
        return "timeout"
    if "nan" in text or "inf" in text or "overflow" in text:
        return "nonfinite_or_overflow"
    if "syntax" in text or "attributeerror" in text or "typeerror" in text:
        return "implementation_error"
    return "execution_failure"
