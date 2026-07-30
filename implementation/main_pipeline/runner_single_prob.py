# runner.py (FINAL VERSION: STRICT RESIDUAL ENFORCEMENT)
import argparse
import csv
import copy
import json
import time
import random
import traceback
import signal
import re
from typing import Any, Dict, Tuple, Optional
import numpy as np
import os
import datetime
import faulthandler
import subprocess
import warnings

# Project imports
from formulator_v3 import formulate_problem, extract_problem_features
from planner_agent_v2 import generate_plans, retrieve_textbook_context, infer_solver_method_candidates
from coder_agent_v3_robust import generate_solver_code
from critic_agent_v2 import debug_code
from plan_selector_v2 import score_plans_with_llm, choose_best_plan_with_llm
from analytic_utils import analytic_solution, implicit_solution_residual
from problem_lists_0125 import get_problem_by_id, list_problem_ids
from plan_evaluator import evaluate_plan, evaluate_plans, stability_view, summarize_plan_evaluations
from llm_utils import format_api_cost_report, get_api_cost_report, reset_api_cost_tracker
from pde_spec_sanitizer import strip_evaluator_only_solution_data
from residual_metrics import compute_evaluator_residual_metrics

# Step 7 Agent
from reasoning_agent import analyze_theoretical_fit

VERBOSE = bool(int(os.getenv('RUNNER_VERBOSE', '0')))


def _resolve_model_config(model_config: Optional[dict[str, str]] = None) -> dict[str, str]:
    defaults = {
        "formulator": os.getenv("LLM_MODEL_FORMULATOR", os.getenv("LLM_MODEL", "gpt-4.1")),
        "planner": os.getenv("LLM_MODEL_PLANNER", os.getenv("LLM_MODEL", "gpt-4.1-mini")),
        "selector": os.getenv("LLM_MODEL_SELECTOR", os.getenv("LLM_MODEL", "gpt-4.1")),
        "coder": os.getenv("LLM_MODEL_CODER", os.getenv("LLM_MODEL", "gpt-4.1")),
        "critic": os.getenv("LLM_MODEL_CRITIC", os.getenv("LLM_MODEL", "gpt-4.1")),
        "reasoner": os.getenv("LLM_MODEL_REASONER", os.getenv("LLM_MODEL", "gpt-4.1")),
    }
    if model_config:
        defaults.update({k: v for k, v in model_config.items() if v})
    return defaults


def _normalize_math_expression_for_codegen(expr: str) -> str:
    normalized = expr.replace("^", "**")
    replacements = {
        "sin": "np.sin",
        "cos": "np.cos",
        "tan": "np.tan",
        "exp": "np.exp",
        "sqrt": "np.sqrt",
        "log": "np.log",
    }
    for name, replacement in replacements.items():
        normalized = re.sub(rf"(?<![\w.]){name}\s*\(", f"{replacement}(", normalized)
    normalized = re.sub(r"(?<![\w.])pi(?![\w.])", "np.pi", normalized)
    return normalized


def _normalize_codegen_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _normalize_codegen_metadata(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_codegen_metadata(item) for item in value]
    if isinstance(value, str):
        return _normalize_math_expression_for_codegen(value)
    return value


def _flatten_source_metadata(pde_spec: dict) -> dict[str, Any]:
    source_data: dict[str, Any] = {}
    for key in ("source_terms", "source_term", "forcing", "forcing_term", "rhs"):
        value = pde_spec.get(key)
        if value is None:
            continue
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                if subkey not in source_data:
                    source_data[subkey] = subvalue
                else:
                    source_data[f"{key}_{subkey}"] = subvalue
        else:
            source_data[key] = value
    return source_data


def _coerce_float_time(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        constants = {
            "pi": np.pi,
            "np.pi": np.pi,
            "2*pi": 2 * np.pi,
            "2*np.pi": 2 * np.pi,
        }
        if stripped in constants:
            return float(constants[stripped])
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _extract_time_span_from_text(text: str | None) -> Optional[list[float]]:
    if not text:
        return None
    normalized = (
        text.replace("∈", " in ")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )
    patterns = (
        r"t\s+in\s*[\[(]\s*([0-9.+\-eE]+)\s*,\s*([0-9.+\-eE]+)\s*[\])]",
        r"t\s*=\s*([0-9.+\-eE]+)\s*(?:to|,)\s*([0-9.+\-eE]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            start = _coerce_float_time(match.group(1))
            end = _coerce_float_time(match.group(2))
            if start is not None and end is not None:
                return [start, end]
    return None


def _get_structured_time_span(spec: dict[str, Any]) -> Optional[list[float]]:
    for key in ("t_span", "time_span"):
        value = spec.get(key)
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            start = _coerce_float_time(value[0])
            end = _coerce_float_time(value[1])
            if start is not None and end is not None:
                return [start, end]
    for key in ("final_time", "t_final", "T"):
        end = _coerce_float_time(spec.get(key))
        if end is not None:
            return [0.0, end]
    time_meta = spec.get("time")
    if isinstance(time_meta, dict):
        for key in ("t_span", "time_span", "pdebench_t_span", "codepde_prompt_t_span"):
            value = time_meta.get(key)
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                start = _coerce_float_time(value[0])
                end = _coerce_float_time(value[1])
                if start is not None and end is not None:
                    return [start, end]
        for key in ("final_time", "t_final", "T"):
            end = _coerce_float_time(time_meta.get(key))
            if end is not None:
                return [0.0, end]
    return None


def _normalize_time_metadata(pde_spec: dict[str, Any], problem: dict | None = None) -> dict[str, Any]:
    if not pde_spec.get("time_dependent"):
        return pde_spec

    time_span = _get_structured_time_span(pde_spec)
    if time_span is None and problem:
        time_span = _get_structured_time_span(problem)
    if time_span is None:
        time_span = _extract_time_span_from_text(pde_spec.get("description"))
    if time_span is None and problem:
        time_span = _extract_time_span_from_text(problem.get("description"))

    if time_span is None:
        raise ValueError(
            f"Time-dependent problem {pde_spec.get('id')} lacks a structured or parsable time interval."
        )

    pde_spec["t_span"] = [float(time_span[0]), float(time_span[1])]
    pde_spec["final_time"] = float(time_span[1])
    return pde_spec


def _enforce_plan_time_span(pde_spec: dict[str, Any], plans: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not pde_spec.get("time_dependent"):
        return plans, []
    time_span = _get_structured_time_span(pde_spec)
    if time_span is None:
        raise ValueError(f"Cannot enforce plan time span for {pde_spec.get('id')}: missing t_span.")

    t0, t_final = time_span
    adjusted: list[dict[str, Any]] = []
    fixed_plans: list[dict[str, Any]] = []
    for plan in plans:
        plan_copy = copy.deepcopy(plan)
        time_cfg = plan_copy.setdefault("time_stepping", {})
        if not isinstance(time_cfg, dict):
            time_cfg = {}
            plan_copy["time_stepping"] = time_cfg

        old_t_final = time_cfg.get("t_final")
        old_nt = time_cfg.get("Nt")
        old_dt = time_cfg.get("dt")
        changed = False

        old_t_final_float = _coerce_float_time(old_t_final)
        if old_t_final_float is None or not np.isclose(old_t_final_float, t_final, rtol=1e-12, atol=1e-12):
            time_cfg["t_final"] = float(t_final)
            changed = True

        dt_float = _coerce_float_time(old_dt)
        if dt_float is not None and dt_float > 0:
            new_nt = max(1, int(round((t_final - t0) / dt_float)))
            if old_nt is not None and old_nt != new_nt:
                time_cfg["Nt"] = new_nt
                changed = True

        if changed:
            adjusted.append(
                {
                    "plan_id": plan_copy.get("plan_id"),
                    "old_t_final": old_t_final,
                    "new_t_final": time_cfg.get("t_final"),
                    "old_Nt": old_nt,
                    "new_Nt": time_cfg.get("Nt"),
                    "dt_preserved": old_dt,
                }
            )
        fixed_plans.append(plan_copy)
    return fixed_plans, adjusted


def _merge_catalog_solver_metadata(pde_spec: dict, problem: dict | None) -> dict:
    if not problem:
        return pde_spec

    # These are legitimate PDE inputs for solver construction. They are not
    # analytic-solution answer keys, and manufactured forcing must be preserved.
    solver_input_keys = (
        "domain",
        "boundary_conditions",
        "initial_condition",
        "parameters",
        "forcing",
        "forcing_term",
        "source_terms",
        "source_term",
        "rhs",
        "t_span",
        "time_span",
        "final_time",
        "description",
        "pdebench_source",
    )
    for key in solver_input_keys:
        if problem.get(key) is not None and pde_spec.get(key) in (None, {}, []):
            pde_spec[key] = _normalize_codegen_metadata(problem.get(key))

    # Keep evaluator-side analytic data available, but downstream planner/coder
    # compactors intentionally do not expose the formula to code-generation LLMs.
    if problem.get("analytic_solution") is not None and pde_spec.get("analytic_solution") in (None, {}, []):
        pde_spec["analytic_solution"] = _normalize_codegen_metadata(problem.get("analytic_solution"))

    source_data = _flatten_source_metadata(pde_spec)
    if source_data:
        pde_spec["source_terms"] = source_data

    return pde_spec


def _patch_known_problem_metadata(pde_spec: dict, problem: dict | None = None) -> dict:
    pde_spec = _merge_catalog_solver_metadata(pde_spec, problem)
    pde_spec = _normalize_time_metadata(pde_spec, problem)
    problem_id = pde_spec.get("id")
    if problem_id == "poisson_2d_unit_disk_smooth_manufactured":
        pde_spec["domain"] = {
            "description": "Unit disk x^2 + y^2 <= 1 centered at the origin",
            "bounds": {"x": [-1.0, 1.0], "y": [-1.0, 1.0]},
            "geometry": "unit_disk",
            "center": [0.0, 0.0],
            "radius": 1.0,
        }
        pde_spec["boundary_conditions"] = {
            "type": "Dirichlet",
            "values": {"u": 0.0},
            "boundary": "x^2 + y^2 = 1",
        }
        pde_spec["spatial_variables"] = ["x", "y"]
        pde_spec["forcing"] = {
            "f_expression": "16 * (x**3 - 3*x*y**2)",
            "space_variables": ["x", "y"],
        }
        pde_spec["source_terms"] = {
            "f_expression": "16 * (x**3 - 3*x*y**2)",
            "space_variables": ["x", "y"],
        }
        pde_spec["analytic_solution"] = {
            "type": "explicit",
            "expression": "(1 - x**2 - y**2) * (x**3 - 3*x*y**2)",
            "space_variables": ["x", "y"],
            "domain_mask": "x**2 + y**2 <= 1",
        }
    if problem_id == "laplace_2d_lshape_reentrant_singularity":
        pde_spec["domain"] = {
            "description": "L-shaped domain Omega = (-1,1)^2 minus ([0,1] x [-1,0])",
            "bounds": {"x": [-1.0, 1.0], "y": [-1.0, 1.0]},
            "excluded_region": {"x": [0.0, 1.0], "y": [-1.0, 0.0]},
        }
        pde_spec["spatial_variables"] = ["x", "y"]
        pde_spec["analytic_solution"] = {
            "type": "explicit",
            "expression": "r**(2/3) * np.sin((2/3) * theta)",
            "space_variables": ["x", "y"],
            "coordinate_system": "polar",
            "polar_origin": [0.0, 0.0],
            "theta_range": [0.0, float(1.5 * np.pi)],
        }
    return pde_spec


def _save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _save_text(text: str, path: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _save_csv(rows: list[dict[str, Any]], path: str) -> None:
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["empty"])
        return

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value)
                    for key, value in row.items()
                }
            )


def _sanitize(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(s))


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _build_runnable_solver_script() -> str:
    return """#!/usr/bin/env python3
# This standalone script reruns the generated `solve_pde(pde_spec, plan)`.
# The residual reported below comes directly from the generated solver's
# returned `result["residual"]` field.

import argparse
import json
import time
from pathlib import Path

import numpy as np


def _summarize_array(name, value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        return f"{name}: scalar={arr.item()}"
    finite = np.isfinite(arr)
    if np.any(finite):
        finite_vals = arr[finite]
        return (
            f"{name}: shape={arr.shape}, dtype={arr.dtype}, "
            f"min={float(np.min(finite_vals)):.6g}, max={float(np.max(finite_vals)):.6g}"
        )
    return f"{name}: shape={arr.shape}, dtype={arr.dtype}, all_nonfinite=True"


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Run a saved generated PDE solver.")
    parser.add_argument("--pde-spec", default="pde_spec.json", help="Path to the PDE specification JSON file.")
    parser.add_argument("--plan", default="plan.json", help="Path to the plan JSON file.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    pde_spec_path = (base_dir / args.pde_spec).resolve() if not Path(args.pde_spec).is_absolute() else Path(args.pde_spec)
    plan_path = (base_dir / args.plan).resolve() if not Path(args.plan).is_absolute() else Path(args.plan)

    pde_spec = strip_evaluator_only_solution_data(_load_json(pde_spec_path))
    plan = _load_json(plan_path)

    print("=" * 72)
    print("Problem")
    print("=" * 72)
    print(f"id: {pde_spec.get('id')}")
    print(f"family: {pde_spec.get('family')}")
    print(f"dimension: {pde_spec.get('dimension')}")
    print(f"time_dependent: {pde_spec.get('time_dependent')}")
    print("description:")
    print(pde_spec.get("description", "<missing description>"))
    print("=" * 72)
    print("Plan")
    print("=" * 72)
    print(f"plan_id: {plan.get('plan_id')}")
    print(plan.get("description", "<missing plan description>"))
    print("=" * 72)

    t0 = time.time()
    result = solve_pde(pde_spec, plan)
    elapsed = time.time() - t0

    print("Result")
    print("=" * 72)
    print("This run uses the generated solve_pde(...) above to compute the residual.")
    print(f"runtime_s: {elapsed:.6f}")
    print(_summarize_array("u", result.get("u")))
    if "residual" in result and result.get("residual") is not None:
        print(_summarize_array("residual", result.get("residual")))
    else:
        print("residual: <missing>")
    coords = result.get("coords", {}) or {}
    print(f"coord_keys: {sorted(coords.keys())}")
    if result.get("t") is not None:
        print(_summarize_array("t", result.get("t")))


if __name__ == "__main__":
    main()
"""


def _save_runnable_solver_artifacts(
    code_log_dir: str,
    artifact_name: str,
    final_code: str,
    pde_spec: dict,
    plan: dict,
) -> dict[str, str]:
    os.makedirs(code_log_dir, exist_ok=True)
    clean_code = _strip_code_fences(final_code)

    pde_spec_path = os.path.join(code_log_dir, f"{artifact_name}_pde_spec.json")
    plan_path = os.path.join(code_log_dir, f"{artifact_name}_plan.json")
    solver_script_path = os.path.join(code_log_dir, f"{artifact_name}_run.py")

    _save_json(_solver_visible_pde_spec(pde_spec), pde_spec_path)
    _save_json(plan, plan_path)

    script_text = clean_code.rstrip() + "\n\n" + _build_runnable_solver_script()
    _save_text(script_text, solver_script_path)

    return {
        "pde_spec_path": pde_spec_path,
        "plan_path": plan_path,
        "solver_script_path": solver_script_path,
    }


def _validate_saved_solver_script(script_path: str) -> None:
    proc = subprocess.run(
        ["python", "-m", "py_compile", script_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Saved runnable solver script failed syntax validation: {err}")
def _analytic_availability_note(pde_spec: dict) -> str:
    anal = pde_spec.get("analytic_solution", None)
    if anal is None:
        return "No analytic_solution field is present in pde_spec; using residual-based evaluation."
    if isinstance(anal, dict):
        anal_type = anal.get("type")
        if anal_type == "implicit":
            return "Implicit analytic relation detected; using residual-based evaluation."
        expr = anal.get("expression", anal.get("fields"))
        if expr in (None, "", {}, []):
            return "analytic_solution is present but does not contain an explicit evaluable expression; using residual-based evaluation."
        return "analytic_solution exists but could not be evaluated on the current grid; using residual-based evaluation."
    return "analytic_solution is not in an evaluable explicit format; using residual-based evaluation."


def _make_coarse_plan(plan: dict, scale_factor: int = 4) -> dict:
    """Creates a low-res version of the plan for stability/syntax checking."""
    coarse = json.loads(json.dumps(plan))  # Deep copy
    spatial = coarse.get("spatial_discretization", {})
    
    for key in ["Nx", "Ny", "Nz"]:
        if spatial.get(key):
            try:
                val = int(spatial[key])
                spatial[key] = max(16, val // scale_factor)
            except (ValueError, TypeError):
                pass 
    
    coarse["description"] = f"[COARSE PRE-CHECK] {coarse.get('description', '')}"
    return coarse


def _domain_spacings_from_plan(pde_spec: dict, plan: dict) -> dict[str, float]:
    domain = (pde_spec.get("domain", {}) or {}).get("bounds", {})
    spatial = plan.get("spatial_discretization", {}) or {}
    axis_map = {"x": "Nx", "y": "Ny", "z": "Nz"}
    spacings: dict[str, float] = {}
    for axis, nkey in axis_map.items():
        bounds = domain.get(axis)
        n = spatial.get(nkey)
        if isinstance(bounds, list) and len(bounds) == 2 and n not in (None, 0):
            try:
                n_int = int(n)
                if n_int > 1:
                    spacings[axis] = abs(float(bounds[1]) - float(bounds[0])) / n_int
            except Exception:
                pass
    return spacings


def assess_plan_stability(pde_spec: dict, plan: dict) -> dict[str, Any]:
    """
    Backward-compatible stability view derived from the structured Plan Evaluator.
    """
    return stability_view(evaluate_plan(pde_spec, plan))

    issues: list[str] = []
    strengths: list[str] = []
    score = 100

    spatial = plan.get("spatial_discretization", {}) or {}
    time_cfg = plan.get("time_stepping", {}) or {}
    scheme = str(spatial.get("scheme", "")).lower()
    method = str(time_cfg.get("method", "")).lower()
    mode = str(time_cfg.get("explicit_or_implicit", "")).lower()
    dt = time_cfg.get("dt")

    family = str(pde_spec.get("family", "")).lower()
    bc = pde_spec.get("boundary_conditions", {}) or {}
    bc_type = str(bc.get("type", bc) if isinstance(bc, dict) else bc).lower()
    time_dependent = bool(pde_spec.get("time_dependent", False))
    stiff = bool(pde_spec.get("stiff", False))
    dim = int(pde_spec.get("dimension", pde_spec.get("spatial_dimension", 1)) or 1)

    eq_text = " ".join(str(v).lower() for v in (
        family,
        pde_spec.get("governing_equation", ""),
        pde_spec.get("description", ""),
        bc_type,
    ))

    transport_like = any(tok in eq_text for tok in ("advection", "transport", "burgers", "hyperbolic", "flux"))
    diffusion_like = any(tok in eq_text for tok in ("diffusion", "heat", "parabolic", "viscous", "reaction-diffusion"))
    elliptic_like = any(tok in eq_text for tok in ("poisson", "laplace", "elliptic", "darcy", "stokes"))
    periodic = "periodic" in bc_type
    high_order = int(pde_spec.get("order", 2) or 2) >= 4 or any(tok in eq_text for tok in ("cahn-hilliard", "kuramoto", "korteweg", "biharmonic"))

    spacings = _domain_spacings_from_plan(pde_spec, plan)
    min_dx = min(spacings.values()) if spacings else None

    if periodic and "spectral" in scheme:
        strengths.append("Periodic boundary conditions align well with spectral discretization.")
    if diffusion_like and (mode == "implicit" or method in ("crank_nicolson", "backward_euler", "adi")):
        strengths.append("Implicit treatment matches diffusion-dominated stability needs.")
    if transport_like and any(tok in scheme for tok in ("finite_volume", "upwind")):
        strengths.append("Transport-like structure is matched by conservative/upwind-style spatial discretization.")
    if stiff and any(tok in method for tok in ("imex", "bdf", "implicit", "adi", "etd")):
        strengths.append("Time integrator appears to address stiffness explicitly.")

    if time_dependent and method in ("", "none", "null"):
        issues.append("Time-dependent problem is missing a concrete time integrator.")
        score -= 40
    if time_dependent and dt in (None, "", "null"):
        issues.append("Time-dependent problem is missing an explicit timestep specification.")
        score -= 18

    if elliptic_like and time_dependent and method not in ("", "none", "null"):
        issues.append("Steady elliptic-looking problem appears to include time stepping.")
        score -= 35
    if (elliptic_like and not time_dependent) and method not in ("", "none", "null"):
        issues.append("Steady-state problem should not require a time integrator.")
        score -= 35
    if transport_like and "central" in method and "explicit" in mode:
        issues.append("Explicit centered transport discretizations may be non-dissipative and fragile.")
        score -= 25
    if transport_like and mode == "explicit" and not any(tok in scheme for tok in ("finite_volume", "upwind", "weno", "tvd", "godunov")):
        issues.append("Explicit transport-like problem lacks an obviously robust upwind/conservative spatial treatment.")
        score -= 18
    if periodic and "spectral" not in scheme and "finite_volume" not in scheme and "finite_difference" not in scheme:
        issues.append("Periodic problem uses an unusual spatial discretization choice.")
        score -= 10
    if high_order and not any(tok in (scheme + " " + method) for tok in ("spectral", "imex", "implicit", "etd", "bdf", "semi")):
        issues.append("High-order operator may be under-protected against stiffness.")
        score -= 28
    if stiff and mode == "explicit":
        issues.append("Stiff problem paired with explicit time stepping.")
        score -= 40
    if diffusion_like and mode == "explicit":
        issues.append("Diffusion-dominated problem paired with explicit time stepping.")
        score -= 28
    if diffusion_like and dim >= 2 and mode == "explicit":
        issues.append("Multidimensional diffusion with explicit stepping is especially sensitive to stability limits.")
        score -= 12
    if high_order and mode == "explicit":
        issues.append("High-order operator with explicit stepping is especially prone to stiffness-driven instability.")
        score -= 18
    if transport_like and method in ("crank_nicolson", "backward_euler") and "finite_volume" not in scheme:
        issues.append("Highly dissipative implicit stepping may be suboptimal for transport-dominated structure.")
        score -= 8

    if time_dependent and mode == "explicit" and dt is not None and min_dx is not None:
        try:
            dt_val = float(dt)
            cfl_ratio = dt_val / max(min_dx, 1e-12)
            if diffusion_like:
                threshold = (min_dx ** 2) / max(2 * dim, 1)
                soft_threshold = 0.5 * threshold
                if dt_val > threshold:
                    issues.append("Explicit dt appears large relative to parabolic stability scaling.")
                    score -= 40
                elif dt_val > soft_threshold:
                    issues.append("Explicit dt is close to a restrictive parabolic stability limit.")
                    score -= 18
                else:
                    strengths.append("Explicit dt is at least consistent with a parabolic-scale restriction.")
            elif transport_like:
                if cfl_ratio > 1.0:
                    issues.append("Explicit dt appears large relative to a transport CFL-style scaling.")
                    score -= 35
                elif cfl_ratio > 0.8:
                    issues.append("Explicit dt sits near a transport CFL-style limit.")
                    score -= 15
                else:
                    strengths.append("Explicit dt appears compatible with a transport CFL-style scale.")
        except Exception:
            pass
    elif time_dependent and mode == "explicit" and (dt in (None, "", "null") or min_dx is None):
        issues.append("Explicit scheme lacks enough discretization detail for a meaningful pre-execution stability check.")
        score -= 20

    if dim >= 2 and diffusion_like and method == "adi":
        strengths.append("ADI is a natural multidimensional implicit strategy here.")

    score = max(0, min(100, score))
    if score >= 85:
        label = "low_risk"
    elif score >= 60:
        label = "moderate_risk"
    else:
        label = "high_risk"

    return {
        "plan_id": plan.get("plan_id"),
        "stability_score": score,
        "stability_label": label,
        "strengths": strengths,
        "issues": issues,
    }


def summarize_stability_assessments(assessments: list[dict[str, Any]], selected_plan_id: str | None = None) -> dict[str, Any]:
    counts = {"low_risk": 0, "moderate_risk": 0, "high_risk": 0}
    for item in assessments:
        label = item.get("stability_label")
        if label in counts:
            counts[label] += 1
    selected = next((item for item in assessments if item.get("plan_id") == selected_plan_id), None)
    return {
        "counts": counts,
        "selected_plan_stability": selected,
        "all_plan_stability": assessments,
    }


def _plan_signature(plan: dict[str, Any]) -> tuple[Any, ...]:
    spatial = plan.get("spatial_discretization", {}) or {}
    time_cfg = plan.get("time_stepping", {}) or {}
    return (
        spatial.get("scheme"),
        spatial.get("order"),
        time_cfg.get("method"),
        time_cfg.get("explicit_or_implicit"),
        time_cfg.get("order"),
    )


def deduplicate_plans(plans: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    deduped: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen_signatures: dict[tuple[Any, ...], str] = {}

    for plan in plans:
        sig = _plan_signature(plan)
        if sig in seen_signatures:
            dropped.append(
                {
                    "plan_id": plan.get("plan_id"),
                    "duplicate_of": seen_signatures[sig],
                    "signature": list(sig),
                }
            )
            continue
        seen_signatures[sig] = str(plan.get("plan_id"))
        deduped.append(plan)
    return deduped, dropped


################################################################################
# Generic Residual Logic (LLM-Driven)
################################################################################

def _coords_from_result(result: dict):
    coords = result.get("coords", {}) or {}
    out = {}
    for k, value in coords.items():
        if k != "t" and value is not None:
            out[k] = np.asarray(value)
    return out


def _infer_cell_volume(coords: dict, verbose: bool = False) -> float:
    spacings = []
    for k, arr in (coords or {}).items():
        a = np.asarray(arr)
        if a.ndim == 1 and a.size > 1:
            h = float(np.mean(np.diff(a)))
            if np.isfinite(h) and h > 0:
                spacings.append(h)
    if not spacings:
        return 1.0
    return float(np.prod(spacings))


def _analytic_space_vars(pde_spec: dict, coords: dict) -> list[str]:
    anal = pde_spec.get("analytic_solution")
    if isinstance(anal, dict) and anal.get("space_variables"):
        return [v for v in anal.get("space_variables", []) if v in coords]
    spatial_variables = pde_spec.get("spatial_variables")
    if isinstance(spatial_variables, (list, tuple)) and spatial_variables:
        return [v for v in spatial_variables if v in coords]
    domain = pde_spec.get("domain", {}) or {}
    bounds = domain.get("bounds") if isinstance(domain, dict) else None
    if isinstance(bounds, dict):
        return [v for v in bounds if v in coords]
    if isinstance(domain, dict):
        domain_vars = [
            v for v, value in domain.items()
            if v in coords and isinstance(value, (list, tuple)) and len(value) == 2
        ]
        if domain_vars:
            return domain_vars
    return [v for v in (coords or {}) if v != "t"]


def _grid_shape_from_coords(coords: dict, pde_spec: dict) -> tuple[int, ...] | None:
    space_vars = _analytic_space_vars(pde_spec, coords)
    if not space_vars:
        return None

    arrays = [np.asarray(coords[v]) for v in space_vars]
    if all(a.ndim == 1 for a in arrays):
        return tuple(int(a.size) for a in arrays)
    if arrays and all(a.shape == arrays[0].shape for a in arrays):
        return tuple(int(n) for n in arrays[0].shape)
    return None


def _num_analytic_fields(pde_spec: dict) -> int | None:
    anal = pde_spec.get("analytic_solution")
    if isinstance(anal, dict):
        field_order = anal.get("field_order")
        if isinstance(field_order, (list, tuple)) and field_order:
            return len(field_order)

        expr = anal.get("expression", anal.get("fields"))
        if isinstance(expr, dict):
            return len(expr)
        if isinstance(expr, (list, tuple)):
            return len(expr)

    if isinstance(anal, (list, tuple)):
        return len(anal)
    return None


def _infer_component_axis(
    shape: tuple[int, ...],
    grid_shape: tuple[int, ...] | None,
    expected_fields: int | None = None,
) -> int | None:
    if not grid_shape or len(shape) != len(grid_shape) + 1:
        return None

    candidates = [
        axis
        for axis, size in enumerate(shape)
        if tuple(shape[:axis] + shape[axis + 1:]) == grid_shape
        and (expected_fields is None or size == expected_fields)
    ]
    if candidates:
        return candidates[0]

    candidates = [
        axis
        for axis, size in enumerate(shape)
        if tuple(shape[:axis] + shape[axis + 1:]) == grid_shape and size <= 16
    ]
    return candidates[0] if candidates else None


def _expected_num_fields_for_result(u_arr: np.ndarray, coords: dict, pde_spec: dict) -> int | None:
    grid_shape = _grid_shape_from_coords(coords, pde_spec)
    analytic_fields = _num_analytic_fields(pde_spec)
    comp_axis = _infer_component_axis(tuple(u_arr.shape), grid_shape, analytic_fields)
    if comp_axis is not None:
        return int(u_arr.shape[comp_axis])
    if grid_shape and tuple(u_arr.shape) == grid_shape and analytic_fields and analytic_fields > 1:
        return 1
    return None


def _align_exact_to_result(
    u_exact: np.ndarray,
    u_final: np.ndarray,
    coords: dict,
    pde_spec: dict,
) -> np.ndarray:
    if u_exact.shape == u_final.shape:
        return u_exact

    grid_shape = _grid_shape_from_coords(coords, pde_spec)
    analytic_fields = _num_analytic_fields(pde_spec)
    exact_axis = _infer_component_axis(tuple(u_exact.shape), grid_shape, analytic_fields)
    final_axis = _infer_component_axis(tuple(u_final.shape), grid_shape, analytic_fields)

    if exact_axis is not None and final_axis is not None:
        moved = np.moveaxis(u_exact, exact_axis, final_axis)
        if moved.shape == u_final.shape:
            return moved

    if exact_axis is not None and grid_shape and tuple(u_final.shape) == grid_shape:
        first_field = np.take(u_exact, 0, axis=exact_axis)
        if first_field.shape == u_final.shape:
            return first_field

    if u_exact.size == u_final.size:
        return u_exact.reshape(u_final.shape)

    raise ValueError(f"u_exact shape {u_exact.shape} != u_final shape {u_final.shape}")


def _domain_evaluation_mask(coords: dict, pde_spec: dict, target_shape: tuple[int, ...]) -> np.ndarray | None:
    domain = pde_spec.get("domain") or {}
    problem_id = pde_spec.get("id")
    geometry = str(domain.get("geometry", "")).lower()
    has_cartesian = "x" in coords and "y" in coords
    has_polar = "r" in coords and "theta" in coords
    if not has_cartesian and not has_polar:
        return None
    if has_cartesian:
        x = np.asarray(coords["x"])
        y = np.asarray(coords["y"])
        if x.ndim != 1 or y.ndim != 1:
            return None
        X, Y = np.meshgrid(x, y, indexing="ij")
        R = np.sqrt(X * X + Y * Y)
        Theta = np.arctan2(Y, X)
    else:
        r = np.asarray(coords["r"])
        theta = np.asarray(coords["theta"])
        if r.ndim == 1 and theta.ndim == 1:
            R, Theta = np.meshgrid(r, theta, indexing="ij")
        elif r.shape == theta.shape:
            R, Theta = r, theta
        else:
            return None
        X = R * np.cos(Theta)
        Y = R * np.sin(Theta)

    mask = None
    domain_mask = domain.get("domain_mask") or (pde_spec.get("analytic_solution") or {}).get("domain_mask")
    if isinstance(domain_mask, str) and domain_mask.strip():
        try:
            ns = {
                "__builtins__": {},
                "np": np,
                "x": X,
                "y": Y,
                "r": R,
                "theta": Theta,
                "sqrt": np.sqrt,
                "sin": np.sin,
                "cos": np.cos,
                "abs": np.abs,
                "pi": np.pi,
            }
            candidate = eval(domain_mask.replace("^", "**"), ns)
            mask = np.asarray(candidate, dtype=bool)
        except Exception:
            mask = None

    if mask is None and geometry in {"unit_disk", "disk", "circle"}:
        center = domain.get("center", [0.0, 0.0])
        radius = float(domain.get("radius", domain.get("outer_radius", 1.0)))
        mask = ((X - float(center[0])) ** 2 + (Y - float(center[1])) ** 2) <= radius**2 + 1e-12

    if mask is None and geometry == "annulus":
        center = domain.get("center", [0.0, 0.0])
        inner_radius = float(domain.get("inner_radius", 0.0))
        outer_radius = float(domain.get("outer_radius", domain.get("radius", 1.0)))
        r2 = (X - float(center[0])) ** 2 + (Y - float(center[1])) ** 2
        mask = (r2 >= inner_radius**2 - 1e-12) & (r2 <= outer_radius**2 + 1e-12)

    is_unit_disk = problem_id == "poisson_2d_unit_disk_smooth_manufactured"
    if mask is None and is_unit_disk:
        center = domain.get("center", [0.0, 0.0])
        radius = float(domain.get("radius", 1.0))
        mask = ((X - float(center[0])) ** 2 + (Y - float(center[1])) ** 2) <= radius**2 + 1e-12

    if mask is None:
        return None
    if mask.shape == target_shape:
        return mask

    grid_shape = _grid_shape_from_coords(coords, pde_spec)
    if grid_shape and mask.shape == grid_shape and len(target_shape) == len(grid_shape) + 1:
        comp_axis = _infer_component_axis(target_shape, grid_shape)
        if comp_axis is not None:
            return np.expand_dims(mask, axis=comp_axis)
    return None


# def compute_residual_l2(pde_spec: dict, result: dict) -> tuple[float | None, str]:
#     if "residual" in result and result["residual"] is not None:
#         try:
#             val = result["residual"]
#             if isinstance(val, (float, int)):
#                 return float(val), "provided by solver"
            
#             r = np.asarray(val, dtype=float).ravel()
#             coords_raw = _coords_from_result(result)
#             dv = _infer_cell_volume(coords_raw, verbose=VERBOSE)
#             l2_res = float(np.sqrt(np.sum(r**2) * dv))
#             return l2_res, "computed from residual array"
#         except Exception as e:
#             return None, f"error parsing solver residual: {e}"

#     return None, "solver did not return 'residual'"

# def compute_residual_l2(pde_spec: dict, result: dict) -> tuple[float | None, str]:
#     """
#     Returns a dimensionless residual metric comparable to relative L2 error:
#       rel_res = ||r||_{L2(Ω)} / (||u||_{L2(Ω)} + eps)

#     - If solver returns a scalar residual, we assume it is already a comparable (normalized) metric.
#     - If solver returns a residual field array, we compute the relative L2 residual.
#     - Works for both real- and complex-valued PDEs (uses |.|^2).
#     """
#     if "residual" not in result or result["residual"] is None:
#         return None, "solver did not return 'residual'"

#     try:
#         val = result["residual"]
#         res_arr = np.asarray(val)

#         # Scalar residual: accept it directly (already normalized by solver)
#         if res_arr.ndim == 0:
#             return float(res_arr), "solver returned scalar residual; accepted as normalized metric"

#         # Residual field: compute relative L2
#         r = res_arr
#         coords_raw = _coords_from_result(result)
#         dv = _infer_cell_volume(coords_raw, verbose=VERBOSE)

#         # ||r||_2 = sqrt( sum |r|^2 * dv )
#         num = float(np.sqrt(np.sum(np.abs(r.ravel()) ** 2) * dv))

#         u = np.asarray(result.get("u", 0.0))
#         den = float(np.sqrt(np.sum(np.abs(u.ravel()) ** 2) * dv)) + 1e-12

#         rel = num / den
#         return {"residual": float(num), "relative_residual": float(rel)}, "computed from residual array"

#     except Exception as e:
#         return None, f"error parsing solver residual: {e}"

def compute_residual_l2(
    pde_spec: dict,
    result: dict,
    *,
    plan: dict | None = None,
    solver_source: str | None = None,
    timeout_s: int = 120,
) -> tuple[dict, str]:
    """Compute the evaluator-owned term-balanced ordinary-PDE residual.

    The solver-returned residual is retained only as a legacy diagnostic. The
    authoritative metric is independently reconstructed from evaluator-owned
    PDE operators and normalized by the sum of PDE-term norms.
    """
    return compute_evaluator_residual_metrics(
        pde_spec=pde_spec,
        result=result,
        plan=plan,
        solver_source=solver_source,
        timeout_s=timeout_s,
    )


################################################################################
# Code execution + solver entry point
################################################################################

class SolverTimeoutError(Exception):
    pass


class NumericalInstabilityError(Exception):
    pass

def _timeout_handler(signum, frame):
    raise SolverTimeoutError("Solver execution timed out (exceeded 120 seconds).")


def _solver_visible_pde_spec(pde_spec: dict) -> dict:
    """Return the PDE inputs visible to generated solver code.

    Evaluator-only answer keys must not be available to generated code. Source
    terms, forcing, boundary data, and initial conditions remain visible because
    they are legitimate PDE inputs.
    """
    visible = copy.deepcopy(pde_spec)
    return strip_evaluator_only_solution_data(visible)


def _warning_indicates_instability(warning_obj: warnings.WarningMessage) -> bool:
    text = str(warning_obj.message).lower()
    instability_tokens = (
        "overflow",
        "underflow",
        "invalid value",
        "divide by zero",
    )
    return isinstance(warning_obj.message, RuntimeWarning) and any(token in text for token in instability_tokens)


def _is_instability_exception(exc: Exception) -> bool:
    text = str(exc).lower()
    instability_tokens = (
        "numerical instability",
        "overflow",
        "underflow",
        "invalid value",
        "divide by zero",
        "nan",
        "infinit",
    )
    return isinstance(exc, NumericalInstabilityError) or any(token in text for token in instability_tokens)


def _is_coarse_abort_exception(exc: Exception) -> bool:
    if _is_instability_exception(exc):
        return True

    text = str(exc).lower()
    coarse_abort_tokens = (
        "could not broadcast input array",
        "operands could not be broadcast",
        "broadcast together",
        "shape mismatch",
        "too many indices for array",
        "index out of bounds",
        "boolean index did not match",
    )
    return any(token in text for token in coarse_abort_tokens)


def run_generated_solver(code: str, pde_spec: dict, plan: dict) -> dict:
    """Execute generated code and strictly validate its output structure and stability."""
    
    clean_code = _strip_code_fences(code)
    env: Dict[str, Any] = {}

    try:
        exec(clean_code, env, env)
    except SyntaxError as e:
        raise SyntaxError(f"Generated code has syntax error: {e}") from e

    if "solve_pde" in env and callable(env["solve_pde"]):
        try:
            solver_pde_spec = _solver_visible_pde_spec(pde_spec)
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always", RuntimeWarning)
                with np.errstate(over="warn", under="warn", invalid="warn", divide="warn"):
                    result = env["solve_pde"](solver_pde_spec, plan)
        except Exception as e:
            raise RuntimeError(f"Solver execution failed with runtime error: {e}") from e

        instability_warnings = [w for w in caught_warnings if _warning_indicates_instability(w)]
        if instability_warnings:
            warning_summary = "; ".join(str(w.message) for w in instability_warnings[:3])
            raise NumericalInstabilityError(
                f"Numerical instability detected during solver execution: {warning_summary}"
            )
        
        # --- GENERIC VALIDATION ---
        if not isinstance(result, dict):
            raise TypeError(f"Solver returned {type(result)}, expected dict.")
        if "u" not in result:
            raise KeyError("Solver result is missing the required 'u' key.")
        
        u_val = np.asarray(result["u"])
        
        # Check 1: Scalar Guard
        if u_val.ndim == 0:
            raise ValueError("Solver returned a scalar value for 'u'. Must be an array.")
            
        # Check 2: Coordinate Consistency
        coords = result.get("coords", {})
        if coords:
            spatial_dims = len([k for k, value in coords.items() if k != "t" and value is not None])
            if u_val.ndim < spatial_dims:
                raise ValueError(
                    f"Solver returned 'u' with shape {u_val.shape}, fewer dimensions "
                    f"than the {spatial_dims} spatial coordinates provided."
                )

        # Check 3: STABILITY GUARD
        if not np.all(np.isfinite(u_val)):
            raise NumericalInstabilityError("Numerical Instability Detected: Solution contains NaNs or Infinities.")

        # Check 4: RESIDUAL GUARD (Strict Enforcement)
        # This forces the loop to retry if residual is missing
        if "residual" not in result or result["residual"] is None:
            raise ValueError("Solver result is missing 'residual' (L2 error check). You MUST compute and return it.")

        return result

    raise ValueError("Generated code did not define solve_pde(pde_spec, plan).")

def run_pde_experiment(pde_id, out_dir, problem_catalog: str = "analytic"):
    pde_spec = get_problem_by_id(pde_id, which=problem_catalog)
    
    print("\n=== Step 2: Method-RAG Planning ===")
    
    # 1. RETRIEVAL: Get literature context specific to solver-method candidates
    method_candidates = infer_solver_method_candidates(pde_spec)
    context = retrieve_textbook_context(pde_spec)
    
    # 2. AUDIT: Save the context used for this specific run
    with open(os.path.join(out_dir, "literature_context.txt"), "w") as f:
        f.write("Method candidates:\n")
        for method in method_candidates:
            f.write(f"- {method}\n")
        f.write("\nRetrieved context:\n")
        f.write(context)
        
    # 3. GENERATION: Pass the context to the LLM
    plans = generate_plans(
        pde_spec, 
        num_plans=5, 
        retrieved_context=context
    )
    
    print(f"Method candidates: {', '.join(method_candidates)}")
    print(f"Generated {len(plans)} plans based on: {context[:50]}...")
    return plans

def run_with_critic(
    initial_code: str,
    pde_spec: dict,
    plan: dict,
    max_retries: int = 10,
    code_log_dir: Optional[str] = None,
    phase_name: str = "Dense",
    critic_model: Optional[str] = None,
    abort_on_instability: bool = False,
    timeout_s: int = 120,
) -> Tuple[dict, str, int]:
    
    code = initial_code
    last_err = None

    if code_log_dir is not None:
        os.makedirs(code_log_dir, exist_ok=True)
        _save_text(code, os.path.join(code_log_dir, f"code_{phase_name}_start.py"))

    signal.signal(signal.SIGALRM, _timeout_handler)

    max_attempts = max_retries + 1
    for attempt_idx in range(max_attempts):
        attempt_number = attempt_idx + 1
        print(f"[{phase_name}] attempt {attempt_number}/{max_attempts} (Time Limit: {timeout_s}s)", flush=True)

        try:
            signal.alarm(timeout_s)
            result = run_generated_solver(code, pde_spec, plan)
            signal.alarm(0)

            if code_log_dir is not None:
                _save_text(code, os.path.join(code_log_dir, f"code_{phase_name}_final.py"))
            return result, code, attempt_number

        except Exception as e:
            signal.alarm(0)
            last_err = traceback.format_exc()

            # Smart Error Messages
            if isinstance(e, ValueError) and "scalar" in str(e):
                last_err = f"Output Error: {str(e)}\nPlease reshape 'u' to be an array."
            elif _is_instability_exception(e):
                last_err = f"Stability Error: {str(e)}\nHint: Reduce time step (dt) or check CFL."
            elif _is_coarse_abort_exception(e):
                last_err = f"Shape/Index Error: {str(e)}\nHint: Rebuild coarse-grid array sizes and boundary indexing carefully."
            # NEW: Handle missing residual
            elif isinstance(e, ValueError) and "residual" in str(e):
                last_err = f"Compliance Error: {str(e)}\nPlease implement the residual calculation."
            elif isinstance(e, SolverTimeoutError):
                last_err = f"TimeoutError: Execution exceeded {timeout_s}s. Optimize loops."

            if attempt_idx >= max_retries:
                break

            if abort_on_instability and _is_coarse_abort_exception(e):
                print(
                    f"[{phase_name}] fast stability/shape failure on attempt {attempt_number}/{max_attempts}; "
                    "requesting a robust repair instead of restarting from scratch.",
                    flush=True,
                )

            # Critic repair
            raw_correction = debug_code(code, last_err, pde_spec, plan, model=critic_model)
            code = _strip_code_fences(raw_correction)

            if code_log_dir is not None:
                _save_text(code, os.path.join(code_log_dir, f"code_{phase_name}_fix_{attempt_number}.py"))

    raise RuntimeError(f"Solver failed after {max_attempts} attempts in {phase_name}.\nFailure: {last_err}")


################################################################################
# Orchestration
################################################################################

def run_problem(
    problem_id: str,
    *,
    problem_catalog: str = "analytic",
    global_seed: int = 1,
    output_root: str = "Final_version",
    model_config: Optional[dict[str, str]] = None,
) -> dict:
    reset_api_cost_tracker()
    random.seed(global_seed)
    np.random.seed(global_seed)
    model_config = _resolve_model_config(model_config)
    stage_times: dict[str, float] = {}

    try:
        problem = get_problem_by_id(problem_id, which=problem_catalog)
        problem_description = problem.get("description")
    except Exception as e:
        raise ValueError(f"Error loading problem ID '{problem_id}' from catalog '{problem_catalog}': {e}") from e

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    problem_id_safe = _sanitize(problem_id)
    out_dir = os.path.join(output_root, f"run_{problem_id_safe}_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    code_root = os.path.join(out_dir, "code")
    os.makedirs(code_root, exist_ok=True)

    base_manifest = {
        "problem_id": problem_id,
        "problem_catalog": problem_catalog,
        "seed": global_seed,
        "model_config": model_config,
        "output_dir": out_dir,
    }
    _save_json(base_manifest, os.path.join(out_dir, "run_metadata.json"))

    print("=== Step 1: Formulator ===")
    t_stage = time.time()
    pde_spec = formulate_problem(problem_description, seed=global_seed, model=model_config["formulator"])
    stage_times["formulator_s"] = time.time() - t_stage
    # --- Inject identifiers used by analytic_solution() and logging ---
    pde_spec["id"] = problem.get("id", problem_id)
    pde_spec["family"] = problem.get("family", None)
    pde_spec["dimension"] = problem.get("dimension", pde_spec.get("spatial_dimension"))
    pde_spec["time_dependent"] = problem.get("time_dependent", pde_spec.get("time_dependent"))
    pde_spec = _patch_known_problem_metadata(pde_spec, problem)
    problem_features = pde_spec.get("problem_features") or extract_problem_features(pde_spec)
    feature_info = {
        "problem_features": problem_features,
        "plan_features": [],
    }
    pde_spec["problem_features"] = problem_features

    # print("initial condition =", pde_spec.get("initial_condition", {}))
    # print("expr =", pde_spec.get("analytic_solution", {}).get("expression"))
    # print("params =", pde_spec.get("parameters"))
    if "analytic_solution" in pde_spec and pde_spec["analytic_solution"]:
        sv = pde_spec["analytic_solution"].get("space_variables", [])
        if "t" in sv:
            print("[Runner] Removed 't' from spatial_variables to prevent KeyError.")
            pde_spec["analytic_solution"]["space_variables"] = [v for v in sv if v != "t"]
    # print(pde_spec["analytic_solution"]["space_variables"])
    print(json.dumps(pde_spec, indent=2))
    _save_json(pde_spec, os.path.join(out_dir, "pde_spec.json"))
    _save_json(feature_info, os.path.join(out_dir, "feature_info.json"))

    print("\n=== Step 2: Planner ===")
    t_stage = time.time()
    method_candidates = infer_solver_method_candidates(pde_spec)
    retrieved_context = retrieve_textbook_context(pde_spec)
    _save_text(
        "Method candidates:\n" + "\n".join(f"- {m}" for m in method_candidates) + "\n\nRetrieved context:\n" + retrieved_context,
        os.path.join(out_dir, "literature_context.txt"),
    )
    raw_plans = generate_plans(
        pde_spec,
        num_plans=10,
        retrieved_context=retrieved_context,
        model=model_config["planner"],
    )
    raw_plans, raw_time_adjustments = _enforce_plan_time_span(pde_spec, raw_plans)
    stage_times["planner_s"] = time.time() - t_stage
    _save_json(raw_plans, os.path.join(out_dir, "plans_raw.json"))
    _save_json(raw_time_adjustments, os.path.join(out_dir, "plan_time_adjustments.json"))
    if raw_time_adjustments:
        print("[Time Guard] Corrected planner t_final/Nt to match the problem specification:")
        for item in raw_time_adjustments:
            print(
                f"  {item.get('plan_id')}: t_final {item.get('old_t_final')} -> {item.get('new_t_final')}, "
                f"Nt {item.get('old_Nt')} -> {item.get('new_Nt')}, dt preserved={item.get('dt_preserved')}"
            )
    plans, dedup_dropped = deduplicate_plans(raw_plans)
    plans, dedup_time_adjustments = _enforce_plan_time_span(pde_spec, plans)
    if dedup_time_adjustments:
        raw_time_adjustments.extend(dedup_time_adjustments)
        _save_json(raw_time_adjustments, os.path.join(out_dir, "plan_time_adjustments.json"))
    _save_json(dedup_dropped, os.path.join(out_dir, "plans_dedup_dropped.json"))
    print(f"Generated {len(raw_plans)} plans, kept {len(plans)} after deduplication.")
    plan_evaluations = evaluate_plans(pde_spec, plans)
    evaluation_lookup = {item.get("plan_id"): item for item in plan_evaluations}
    for plan in plans:
        plan["_plan_evaluation"] = evaluation_lookup.get(plan.get("plan_id"))
    stability_assessments = [stability_view(item) for item in plan_evaluations]
    _save_json(plan_evaluations, os.path.join(out_dir, "plan_evaluations.json"))
    _save_json(stability_assessments, os.path.join(out_dir, "plan_stability_assessment.json"))
    print("Plan evaluator summary:")
    for item in plan_evaluations:
        print(
            f"  {item.get('plan_id')}: {item.get('verdict')} "
            f"(total={item.get('total_score')}, stability={item.get('stability_score')})"
        )

    print("\n=== Step 3: Reuse formulated problem features ===")
    feature_info = {
        "problem_features": problem_features,
        "plan_features": [],
    }
    _save_json(feature_info, os.path.join(out_dir, "feature_info.json"))

    print("\n=== Step 4: LLM plan scoring ===")
    t_stage = time.time()
    scored = score_plans_with_llm(
        pde_spec,
        plans,
        feature_info=feature_info,
        retrieved_context=retrieved_context,
        plan_evaluations=plan_evaluations,
        model=model_config["selector"],
    )
    stage_times["selector_scoring_s"] = time.time() - t_stage
    score_map = {d["plan_id"]: d for d in scored if isinstance(d, dict) and "plan_id" in d}

    for pl in plans:
        sc = score_map.get(pl.get("plan_id"), {})
        pl["_llm_score"] = sc.get("score", None)
        pl["_llm_score_rationale"] = sc.get("rationale", "")

    plans_sorted = sorted(
        plans,
        key=lambda p: (p.get("_llm_score") is not None, p.get("_llm_score", -1)),
        reverse=True,
    )
    _save_json(scored, os.path.join(out_dir, "plans_scored.json"))

    surviving_plans = [
        plan
        for plan in plans_sorted
        if (plan.get("_plan_evaluation") or {}).get("verdict") != "reject"
    ]
    rejected_by_evaluator = [
        plan
        for plan in plans_sorted
        if (plan.get("_plan_evaluation") or {}).get("verdict") == "reject"
    ]
    _save_json(rejected_by_evaluator, os.path.join(out_dir, "plans_rejected_by_evaluator.json"))
    if not surviving_plans:
        print("[Plan Evaluator] All plans were rejected; falling back to the scored list so execution can still validate.")
        surviving_plans = plans_sorted

    top_k = min(5, len(surviving_plans))
    selected_plans = surviving_plans[:top_k]
    print(f"Selected top-{top_k} surviving plans by evaluator + LLM score:")
    for p in selected_plans:
        ev = p.get("_plan_evaluation") or {}
        print(
            f"  {p.get('plan_id')}: selector_score={p.get('_llm_score')} "
            f"verdict={ev.get('verdict')} evaluator_total={ev.get('total_score')} "
            f"{p.get('description','')[:80]}"
        )

    print("\n=== Step 5: Coarse-to-Fine CodeGen (With Fresh Restarts) ===")
    t_stage = time.time()
    evaluated_plans = []
    runnable_solver_scripts: list[dict[str, str]] = []

    for plan in selected_plans:
        plan_id = plan.get("plan_id")
        plan_code_dir = os.path.join(code_root, f"plan_{_sanitize(plan_id)}")
        print(f"\n" + "="*60)
        print(f"Evaluating plan_id={plan_id}")
        print("="*60)

        # --- RESTART LOGIC ---
        MAX_RESTARTS = 2
        run_data = None
        last_error = None
        
        for restart_idx in range(MAX_RESTARTS):
            restart_round = restart_idx + 1
            if restart_idx > 0:
                print(f"\n[Restart Triggered] Previous attempt failed. Generating FRESH code (Restart {restart_round}/{MAX_RESTARTS})...")
            
            t0 = time.time()
            try:
                # 1. Generate Initial Code
                code = generate_solver_code(pde_spec, plan, model=model_config["coder"])

                # 2. PHASE 1: COARSE GRID
                coarse_plan = _make_coarse_plan(plan, scale_factor=4)
                print(f"  >> Phase 1: Running Coarse Grid (1/4 res)...")
                _, fixed_code, c_atts = run_with_critic(
                    code, pde_spec, coarse_plan, max_retries=4,
                    code_log_dir=plan_code_dir, phase_name=f"Coarse_R{restart_round}",
                    critic_model=model_config["critic"],
                    abort_on_instability=True,
                )
                print("  >> Coarse Validated. Promoting code to Dense run.")

                # 3. PHASE 2: DENSE GRID
                print("  >> Phase 2: Running Target Dense Grid...")
                result, final_code, d_atts = run_with_critic(
                    fixed_code, pde_spec, plan, max_retries=2,
                    code_log_dir=plan_code_dir, phase_name=f"Dense_R{restart_round}",
                    critic_model=model_config["critic"],
                )
                artifact_name = f"saved_solver_Dense_R{restart_round}"
                artifact_paths = _save_runnable_solver_artifacts(
                    plan_code_dir,
                    artifact_name,
                    final_code,
                    pde_spec,
                    plan,
                )
                _validate_saved_solver_script(artifact_paths["solver_script_path"])

                # --- SUCCESS POST-PROCESSING ---
                runtime_s = time.time() - t0
                total_attempts = c_atts + d_atts
                
                coords = result.get("coords", {}) or {}
                u_all = np.asarray(result["u"])
                t_arr = result.get("t")
                if t_arr is None: t_arr = coords.get("t")

                u_final = u_all
                t_final = None
                if t_arr is not None:
                    t_arr = np.asarray(t_arr)
                    t_final = float(t_arr[-1])
                    Nt = len(t_arr)
                    if u_all.ndim > 0 and Nt > 1:
                        if u_all.shape[0] == Nt: u_final = u_all[-1]
                        elif u_all.shape[-1] == Nt: u_final = u_all[..., -1]


                # Analytic Check
                analytic_skipped = True
                residual_done = False
                l2, mx = None, None
                u_exact = None  
                residual_metrics, residual_note = {"residual": None, "relative_residual": None}, ""
                try:
                    anal = pde_spec.get("analytic_solution", None)
                    if isinstance(anal, dict) and anal.get("type") == "implicit":
                        r_impl = implicit_solution_residual(coords, t_final, pde_spec, u_final)
                        if r_impl is not None:
                            dv = _infer_cell_volume(coords)
                            # absolute implicit residual L2
                            abs_l2 = float(np.sqrt(np.sum(np.abs(r_impl.ravel())**2) * dv))
                            # relative (pick a reference; common choice: ||F(0)|| + eps or ||u|| + eps)
                            # Here: relative to ||u_final|| (simple and consistent)
                            u_arr = np.asarray(u_final)
                            den = float(np.sqrt(np.sum(np.abs(u_arr.ravel())**2) * dv)) + 1e-12
                            rel_l2 = abs_l2 / den
                            residual_done = True
                            abs_res = abs_l2
                            rel_res = rel_l2
                            residual_metrics = {
                                "residual": abs_res,
                                "relative_residual": rel_res,
                                "term_balanced_relative_residual": None,
                                "residual_metric_name": "implicit_analytic_relation_residual",
                                "residual_metric_status": "success",
                                "legacy_solution_normalized_residual": None,
                                "residual_metric_diagnostic": None,
                            }
                            residual_note = "[implicit-analytic residual] evaluated "
                            if abs_res is not None or rel_res is not None:
                                print(f"[Implicit Residual] abs_l2={abs_res} rel_l2_u={rel_res} ({residual_note})")
                            else:
                                print(f"[Implicit Residual skipped] {residual_note}. Keys={list(result.keys())}")
                            # IMPORTANT: skip explicit-analytic L2 comparison since there is no u_exact
                            u_exact = None
                    else:
                        u_final_arr = np.asarray(u_final)
                        expected_fields = _expected_num_fields_for_result(u_final_arr, coords, pde_spec)
                        u_exact = analytic_solution(coords, t_final, pde_spec, expected_num_fields=expected_fields)   # keep raise_on_error=False here
                        if u_exact is not None:
                            u_exact = np.asarray(u_exact)
                            u_exact = _align_exact_to_result(u_exact, u_final_arr, coords, pde_spec)

                            dv = _infer_cell_volume(coords)

                            diff_arr = u_final_arr - u_exact
                            eval_mask = _domain_evaluation_mask(coords, pde_spec, tuple(diff_arr.shape))
                            if eval_mask is not None:
                                diff_vals = diff_arr[eval_mask]
                                exact_vals = u_exact[eval_mask]
                            else:
                                diff_vals = diff_arr.ravel()
                                exact_vals = u_exact.ravel()

                            # Complex-safe L2: use |.|^2
                            num = float(np.sqrt(np.sum(np.abs(diff_vals) ** 2) * dv))
                            den = float(np.sqrt(np.sum(np.abs(exact_vals) ** 2) * dv)) + 1e-12

                            l2 = num / den
                            err = diff_arr

                            grid_shape = _grid_shape_from_coords(coords, pde_spec)
                            component_axis = _infer_component_axis(tuple(err.shape), grid_shape, expected_fields)
                            if eval_mask is not None:
                                mx = float(np.max(np.abs(diff_vals))) if diff_vals.size else None
                            elif component_axis is not None:
                                mx = float(np.max(np.sqrt(np.sum(np.abs(err) ** 2, axis=component_axis))))
                            else:
                                # Scalar field
                                mx = float(np.max(np.abs(err)))

                            analytic_skipped = False
                            abs_res = None
                            rel_res = None
                            residual_note = ""

                        else:
                            print(
                                f"[Analytic] No explicit evaluable analytic solution for "
                                f"id={pde_spec.get('id')} family={pde_spec.get('family')}. "
                                f"{_analytic_availability_note(pde_spec)}"
                            )
                except Exception as e:
                    print(f"[Analytic error] id={pde_spec.get('id')} family={pde_spec.get('family')}: {e}")
                    
                # Residual Check (only if analytic was skipped)
                if analytic_skipped and (not residual_done):
                    try:
                        residual_metrics, residual_note = compute_residual_l2(
                            pde_spec,
                            result,
                            plan=plan,
                            solver_source=final_code,
                            timeout_s=120,
                        )
                        abs_res = residual_metrics.get("residual", None)
                        rel_res = residual_metrics.get("relative_residual", None)

                        if abs_res is not None or rel_res is not None:
                            print(f"[Residual] abs_l2={abs_res} rel_l2_u={rel_res} ({residual_note})")
                        else:
                            print(f"[Residual skipped] {residual_note}. Keys={list(result.keys())}")

                    except Exception as e:
                        print(f"[Residual error] {e}. Keys={list(result.keys())}")


                run_data = {
                    "plan_id": plan_id,
                    "metrics": {
                        "runtime_s": runtime_s,
                        "l2_error": l2,
                        "max_error": mx,
                        "residual_l2": abs_res,
                        "relative_residual": rel_res,
                        "term_balanced_relative_residual": residual_metrics.get(
                            "term_balanced_relative_residual"
                        ),
                        "residual_metric_name": residual_metrics.get("residual_metric_name"),
                        "residual_metric_status": residual_metrics.get("residual_metric_status"),
                        "legacy_solution_normalized_residual": residual_metrics.get(
                            "legacy_solution_normalized_residual"
                        ),
                        "residual_metric_diagnostic": residual_metrics.get(
                            "residual_metric_diagnostic"
                        ),
                        "num_attempts": total_attempts,
                        "restarts_used": restart_idx,
                        "restart_round": restart_round,
                    },
                    "plan": plan,
                    "artifacts": artifact_paths,
                }
                runnable_solver_scripts.append({"plan_id": plan_id, **artifact_paths})
                
                if not analytic_skipped and (not residual_done):
                    print(f"Runtime: {runtime_s:.3f}s, Explicit Analytic Available, L2: {l2:.3e}")

                elif analytic_skipped and residual_done:  
                    print(f"Runtime: {runtime_s:.3f}s, Explicit Analytic Skipped, [Implicit Residual]: abs_l2={abs_res} rel_l2_u={rel_res}")

                elif analytic_skipped and (not residual_done):
                    print(f"Runtime: {runtime_s:.3f}s, Explicit Analytic Skipped, Residual: {residual_metrics}")

                else:
                    print("Check your code logic! This case should not happen.")
                break # Success! Exit restart loop.

            except Exception as e:
                print(f"[Run Failed] Restart {restart_round}: {e}")
                last_error = str(e)
                # Loop continues to next restart attempt...

        if run_data:
            evaluated_plans.append(run_data)
        else:
            print(f"[CRITICAL FAILURE] Plan {plan_id} failed after {MAX_RESTARTS} fresh generations.")
            evaluated_plans.append({"plan_id": plan_id, "error": last_error})
    stage_times["codegen_execution_s"] = time.time() - t_stage

    _save_json(evaluated_plans, os.path.join(out_dir, "evaluated_plans.json"))
    stability_lookup = {item.get("plan_id"): item for item in stability_assessments}
    stability_vs_outcome_rows = []
    for item in evaluated_plans:
        plan_id = item.get("plan_id")
        stab = stability_lookup.get(plan_id, {})
        ev = evaluation_lookup.get(plan_id, {})
        metrics = item.get("metrics", {}) or {}
        stability_vs_outcome_rows.append(
            {
                "plan_id": plan_id,
                "status": "success" if not item.get("error") else "failed",
                "evaluator_verdict": ev.get("verdict"),
                "evaluator_total_score": ev.get("total_score"),
                "evaluator_stability_score": ev.get("stability_score"),
                "evaluator_geometry_score": ev.get("geometry_score"),
                "evaluator_resolution_score": ev.get("resolution_score"),
                "evaluator_cost_score": ev.get("cost_score"),
                "stability_score": stab.get("stability_score"),
                "stability_label": stab.get("stability_label"),
                "runtime_s": metrics.get("runtime_s"),
                "l2_error": metrics.get("l2_error"),
                "residual_l2": metrics.get("residual_l2"),
                "relative_residual": metrics.get("relative_residual"),
                "term_balanced_relative_residual": metrics.get(
                    "term_balanced_relative_residual"
                ),
                "residual_metric_status": metrics.get("residual_metric_status"),
                "legacy_solution_normalized_residual": metrics.get(
                    "legacy_solution_normalized_residual"
                ),
                "num_attempts": metrics.get("num_attempts"),
                "restarts_used": metrics.get("restarts_used"),
                "error": item.get("error"),
            }
        )
    _save_csv(stability_vs_outcome_rows, os.path.join(out_dir, "stability_vs_outcome.csv"))

    # --------------------------------------------------------------------------------
    # Step 6: Final Selection & Analysis
    # --------------------------------------------------------------------------------
    print("\n=== Step 6: Final Selection & Theoretical Analysis ===")
    
    # 1. Selection
    t_stage = time.time()
    decision = choose_best_plan_with_llm(
        pde_spec,
        evaluated_plans,
        retrieved_context=retrieved_context,
        model=model_config["selector"],
    )
    stage_times["final_selection_s"] = time.time() - t_stage
    print(json.dumps(decision, indent=2))
    _save_json(decision, os.path.join(out_dir, "final_decision.json"))

    # 2. Reasoning
    best_id = decision.get("best_plan_id")
    best_plan_data = next((p for p in evaluated_plans if p.get("plan_id") == best_id), None)
    
    if best_plan_data:
        print(f"\n[Analysis] Generating theoretical justification for '{best_id}'...")
        try:
            t_stage = time.time()
            reasoning_rag_context = "\n".join(
                part for part in [
                    best_plan_data.get("plan", {}).get("literature_reference"),
                    retrieved_context,
                ] if part
            )
            _save_text(reasoning_rag_context, os.path.join(out_dir, "selected_plan_rag_context.txt"))
            stability_summary = {
                "legacy_stability_screen": summarize_stability_assessments(stability_assessments, selected_plan_id=best_id),
                "plan_evaluator": summarize_plan_evaluations(plan_evaluations, selected_plan_id=best_id),
            }
            justification = analyze_theoretical_fit(
                pde_spec, 
                best_plan_data.get("plan", {}), 
                best_plan_data.get("metrics", {}),
                selection_reasoning=decision.get("reasoning"),
                rag_context=reasoning_rag_context,
                problem_features=pde_spec.get("problem_features", []),
                stability_summary=stability_summary,
                model=model_config["reasoner"],
            )
            print("\n" + "="*60)
            print("FINAL REPORT")
            print("="*60)
            print(justification)
            print("="*60 + "\n")
            _save_text(justification, os.path.join(out_dir, "final_report.txt"))
            _save_text(justification, os.path.join(out_dir, "theoretical_justification.txt"))
            stage_times["final_report_s"] = time.time() - t_stage
        except Exception as e:
            print(f"Reasoning generation failed: {e}")
    else:
        print("Could not find metrics for the selected plan.")

    api_cost_report = get_api_cost_report()
    _save_json(api_cost_report, os.path.join(out_dir, "api_cost_report.json"))
    print(format_api_cost_report(api_cost_report))

    run_manifest = {
        **base_manifest,
        "family": pde_spec.get("family"),
        "dimension": pde_spec.get("dimension"),
        "time_dependent": pde_spec.get("time_dependent"),
        "method_candidates": method_candidates,
        "num_raw_plans": len(raw_plans),
        "num_deduped_plans": len(plans),
        "num_dedup_dropped": len(dedup_dropped),
        "num_evaluator_accept": sum(1 for item in plan_evaluations if item.get("verdict") == "accept"),
        "num_evaluator_accept_with_modification": sum(1 for item in plan_evaluations if item.get("verdict") == "accept_with_modification"),
        "num_evaluator_reject": sum(1 for item in plan_evaluations if item.get("verdict") == "reject"),
        "num_selected_plans": len(selected_plans),
        "best_plan_id": decision.get("best_plan_id"),
        "runnable_solver_scripts": runnable_solver_scripts,
        "stage_times_s": stage_times,
        "api_cost_totals": api_cost_report.get("totals", {}),
        "api_cost_report_path": os.path.join(out_dir, "api_cost_report.json"),
    }
    _save_json(run_manifest, os.path.join(out_dir, "run_manifest.json"))
    _save_json(stage_times, os.path.join(out_dir, "stage_times.json"))

    return {
        "problem_id": problem_id,
        "out_dir": out_dir,
        "pde_spec": pde_spec,
        "feature_info": feature_info,
        "plans": plans,
        "plan_evaluations": plan_evaluations,
        "plans_scored": scored,
        "evaluated_plans": evaluated_plans,
        "decision": decision,
        "model_config": model_config,
        "runnable_solver_scripts": runnable_solver_scripts,
        "run_manifest": run_manifest,
        "stage_times": stage_times,
        "api_cost_report": api_cost_report,
    }


def main():
    parser = argparse.ArgumentParser(description="Run the PDE pipeline for one benchmark problem.")
    parser.add_argument(
        "--problem-id",
        default="stokes_2d_manufactured_sin_cos",
        help="Problem ID to run.",
    )
    parser.add_argument(
        "--which",
        default="analytic",
        choices=["analytic", "original24", "original_24", "benchmark200", "benchmark_200", "all200", "codepde_data_derived_5", "codepde_data_derived", "data_derived_5", "codepde_pdebench_5", "codepde5", "codepde", "common", "1d3d", "high", "4d8d", "harder", "hard"],
        help="Problem catalog to load the problem from.",
    )
    parser.add_argument(
        "--list-problems",
        action="store_true",
        help="Print the problem IDs available in the selected catalog and exit.",
    )
    parser.add_argument("--seed", type=int, default=1, help="Random seed for the run.")
    parser.add_argument("--output-root", default="Final_version", help="Root directory for outputs.")
    args = parser.parse_args()

    if args.list_problems:
        for problem_id in list_problem_ids(args.which):
            print(problem_id)
        return

    run_problem(
        args.problem_id,
        problem_catalog=args.which,
        global_seed=args.seed,
        output_root=args.output_root,
    )


if __name__ == "__main__":
    main()
