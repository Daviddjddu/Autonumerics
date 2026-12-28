"""Reviewed V1 generation components copied for the isolated V2 integration.

This package intentionally excludes the V1 evaluator, final selector,
reasoner, analytic evaluator, residual evaluator, and monolithic runner.
"""

from .coder_agent_v3_robust import generate_solver_code
from .critic_agent_v2 import debug_code
from .formulator_v3 import extract_problem_features, formulate_problem
from .plan_evaluator import evaluate_plan, evaluate_plans
from .planner_agent_v2 import (
    generate_plans,
    infer_solver_method_candidates,
    retrieve_textbook_context,
)

__all__ = [
    "debug_code",
    "evaluate_plan",
    "evaluate_plans",
    "extract_problem_features",
    "formulate_problem",
    "generate_plans",
    "generate_solver_code",
    "infer_solver_method_candidates",
    "retrieve_textbook_context",
]
