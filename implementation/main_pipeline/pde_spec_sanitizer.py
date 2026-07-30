import re
from typing import Any


def _strip_solution_leakage_from_text(text: str) -> str:
    if not isinstance(text, str):
        return text
    if text.strip().lower() in {
        "from_analytic_solution",
        "from exact solution",
        "from_exact_solution",
        "from manufactured solution",
        "from_manufactured_solution",
    }:
        return "specified_in_problem_statement"

    leak_pattern = re.compile(
        r"\b(?:exact|analytic|closed[- ]form|true|manufactured)\s+solution\b|"
        r"\bsolution\s+is\s+given\s+by\b|"
        r"\bfor\s+reference,\s+obtain\s+u\b",
        re.IGNORECASE,
    )
    resume_pattern = re.compile(
        r"^(?:Solve|Take|Use|Boundary|Initial|No analytic|No closed|Evaluate|The input|with |where )\b"
    )

    kept: list[str] = []
    skipping_formula_continuation = False
    for line in text.splitlines():
        stripped = line.strip()
        if leak_pattern.search(stripped):
            skipping_formula_continuation = True
            continue
        if skipping_formula_continuation:
            if not stripped:
                skipping_formula_continuation = False
                continue
            if resume_pattern.match(stripped):
                skipping_formula_continuation = False
            else:
                continue
        kept.append(line)
    return "\n".join(kept).strip()


def _is_blocked_feature_dict(value: dict[str, Any]) -> bool:
    name = str(value.get("name", "")).lower()
    return name in {
        "analytic_solution_available",
        "exact_solution_available",
        "manufactured_solution_available",
        "closed_form_solution_available",
    }


def strip_evaluator_only_solution_data(value: Any) -> Any:
    """Remove exact-solution answer keys from planner/coder/solver-visible data."""
    if isinstance(value, dict):
        if _is_blocked_feature_dict(value):
            return None
        blocked = {
            "analytic_solution",
            "exact_solution",
            "closed_form_solution",
            "true_solution",
            "manufactured_solution",
            "analytic_solution_present",
            "exact_solution_present",
            "manufactured_solution_present",
            "analytic_solution_status",
            "analytic_solution_source_text",
        }
        return {
            key: strip_evaluator_only_solution_data(item)
            for key, item in value.items()
            if key not in blocked
        }
    if isinstance(value, list):
        cleaned = [strip_evaluator_only_solution_data(item) for item in value]
        return [item for item in cleaned if item is not None]
    if isinstance(value, str):
        return _strip_solution_leakage_from_text(value)
    return value
