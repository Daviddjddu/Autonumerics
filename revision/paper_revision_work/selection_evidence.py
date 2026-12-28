"""Reference-free selection evidence shared by every arm (revision selector, frozen before the main runs).

Layer A  output sanity, cross-candidate agreement, and the V1 code summary.
Layer B  self-convergence: the harness reruns a candidate at 1/2 and 1/4 of its plan resolution and
         reports successive-level differences and the observed order (solution verification, Roache GCI).
Layer C  public checks from public_checks.py: boundary data, steady residual, conservation, bounds.

All numbers are raw and normalized; no pass/fail thresholds are applied here.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from case_protocol import checked_output
from public_checks import REGIONS, run_public_checks


SPATIAL_COUNT_KEYS = {"n", "nx", "ny", "nz", "nr", "ntheta", "n_r", "n_theta", "n_points", "num_points",
                      "npoints", "grid_points", "n_grid", "ngrid", "grid_size", "resolution", "n_cells",
                      "num_cells", "ncells", "n_nodes", "num_nodes", "nodes", "n_elements", "num_elements",
                      "nelem", "n_x", "n_y", "points_per_dim", "n_modes", "num_modes", "modes"}
TIME_COUNT_KEYS = {"nt", "n_t", "n_steps", "num_steps", "nsteps", "steps", "n_time_steps", "num_time_steps",
                   "time_steps"}
STEP_KEYS = {"dx", "dy", "dz", "h", "dr", "dtheta", "mesh_size"}  # spatial spacings
TIME_STEP_KEYS = {"dt", "time_step", "timestep", "delta_t"}


def scale_plan(plan, factor):
    """Scale every recognised spatial resolution parameter by factor (counts) or 1/factor (spacings)."""
    scaled = deepcopy(plan)
    changed = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in list(node.items()):
                name = str(key).lower()
                if isinstance(value, bool):
                    continue
                if isinstance(value, int) and name in SPATIAL_COUNT_KEYS and value >= 4:
                    node[key] = max(4, int(round(value*factor)))
                    changed.append(f"{path}{key}:{value}->{node[key]}")
                elif isinstance(value, (int, float)) and name in STEP_KEYS and value > 0:
                    node[key] = float(value)/factor
                    changed.append(f"{path}{key}:{value}->{node[key]:.4g}")
                else:
                    walk(value, f"{path}{key}.")
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{path}{index}.")

    walk(scaled, "")
    return scaled, changed


def code_summary(source):
    """Same fields as the V1 blind-evaluator code summary."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"parse_error": True}
    imports, functions = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.add(node.name)
    return {"line_count": len(source.splitlines()), "imports": sorted(imports), "functions": sorted(functions),
            "defines_solve_pde": "solve_pde" in functions,
            "code_sha256": hashlib.sha256(source.encode()).hexdigest()}


def _load(task, path):
    values, axes, _shape, _weights, end = checked_output(task, path)
    if end is not None:
        axes = [axes[0] / end] + axes[1:]  # moving boundary: compare in x/s(t)
    return values, axes, end


def _on_grid(values, axes, target_axes, n_fields):
    points = np.stack(np.meshgrid(*target_axes, indexing="ij"), axis=-1).reshape(-1, len(target_axes))
    stacks = values if n_fields > 1 else values[None]
    out = [RegularGridInterpolator(tuple(axes), field, bounds_error=False, fill_value=None)(points)
           for field in stacks]
    return np.stack(out).reshape((n_fields,) + tuple(len(axis) for axis in target_axes))


def _region_mask(problem_id, target_axes):
    if problem_id in REGIONS and len(target_axes) == 2:
        X, Y = np.meshgrid(*target_axes, indexing="ij")
        return REGIONS[problem_id](X, Y)
    return np.ones(tuple(len(axis) for axis in target_axes), dtype=bool)


def _rms(field, mask):
    return float(np.sqrt(np.mean(field[:, mask]**2)))


def output_sanity(values):
    values = np.asarray(values, dtype=float)
    return {"all_finite": bool(np.all(np.isfinite(values))), "min": float(np.min(values)),
            "max": float(np.max(values)), "mean_abs": float(np.mean(np.abs(values))),
            "shape": list(values.shape)}


def _smallest_spatial_count(plan):
    counts = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, int) and not isinstance(value, bool) and str(key).lower() in SPATIAL_COUNT_KEYS:
                    counts.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
    walk(plan)
    return min(counts) if counts else None


def make_coarse_plan(plan, scale_factor=4):
    """V1 runner_single_prob._make_coarse_plan (same rule and description prefix)."""
    coarse = json.loads(json.dumps(plan))
    spatial = coarse.get("spatial_discretization", {})
    if isinstance(spatial, dict):
        for key in ["Nx", "Ny", "Nz"]:
            if spatial.get(key):
                try:
                    spatial[key] = max(16, int(spatial[key]) // scale_factor)
                except (ValueError, TypeError):
                    pass
    coarse["description"] = f"[COARSE PRE-CHECK] {coarse.get('description', '')}"
    return coarse


def _v1_counts(plan):
    spatial = plan.get("spatial_discretization") if isinstance(plan, dict) else None
    if not isinstance(spatial, dict):
        return None
    counts = [spatial[key] for key in ("Nx", "Ny", "Nz") if isinstance(spatial.get(key), int) and spatial[key] > 0]
    return min(counts) if counts else None


def _scaled(plan, factor, v1):
    """Scale spatial resolution by factor. When refining (factor > 1) also shrink the time step by factor**2
    (Nt x factor**2, dt / factor**2) so neither hyperbolic (dt/dx) nor parabolic (dt/dx^2) CFL numbers grow.
    Coarsening leaves time stepping unchanged, which only lowers CFL numbers (as in the V1 coarse pre-check)."""
    scaled = json.loads(json.dumps(plan))
    if v1:
        spatial = scaled["spatial_discretization"]
        for key in ("Nx", "Ny", "Nz"):
            if isinstance(spatial.get(key), int) and not isinstance(spatial.get(key), bool) and spatial[key] > 0:
                spatial[key] = max(2, int(round(spatial[key] * factor)))
    else:
        scaled, _ = scale_plan(plan, factor)
    if factor > 1:
        squared = factor ** 2

        def walk(node):
            if isinstance(node, dict):
                for key, value in list(node.items()):
                    name = str(key).lower()
                    if isinstance(value, bool):
                        continue
                    if isinstance(value, int) and name in TIME_COUNT_KEYS and value > 0:
                        node[key] = int(round(value * squared))
                    elif isinstance(value, (int, float)) and name in TIME_STEP_KEYS and value > 0:
                        node[key] = float(value) / squared
                    else:
                        walk(value)
            elif isinstance(node, list):
                for item in node:
                    walk(item)
        walk(scaled)
    return scaled


def refinement_levels(plan):
    """Two extra spatial levels as (label, plan, count ratio level/base), coarsening whenever possible.

    1. V1-style plans whose V1 coarse pre-check (Nx//4, floor 16) and Nx//2 are both >= 1.5x apart reuse the
       exact pre-check plan, so the candidate's coarse run is not repeated.
    2. Otherwise coarsen by 1/1.5 and 1/2.25 if the coarsest level keeps >= 9 points (stable, cheap).
    3. Otherwise refine by 2 and 4 with the time step reduced by the square of the factor.
    """
    v1 = _v1_counts(plan) is not None
    base = _v1_counts(plan) if v1 else _smallest_spatial_count(plan)
    if base is None:
        return None
    if v1:
        quarter, half = make_coarse_plan(plan, 4), make_coarse_plan(plan, 2)
        n4, n2 = _v1_counts(quarter), _v1_counts(half)
        if base / n2 >= 1.5 and n2 / n4 >= 1.5:
            return [("v1_coarse_precheck", quarter, n4 / base), ("half", half, n2 / base)]
    if round(base / 2.25) >= 9:
        return [("coarse_1_over_1.5", _scaled(plan, 1/1.5, v1), 1/1.5),
                ("coarse_1_over_2.25", _scaled(plan, 1/2.25, v1), 1/2.25)]
    return [("refine_x2_dt_over_4", _scaled(plan, 2.0, v1), 2.0),
            ("refine_x4_dt_over_16", _scaled(plan, 4.0, v1), 4.0)]


def self_convergence(problem_id, task, base_dir, base_plan, rerun):
    """rerun(label, plan, factor=...) executes the same code with another plan and returns (status, output)."""
    try:
        base_values, base_axes, base_end = _load(task, base_dir / "solver_output.npz")
    except (ValueError, KeyError, OSError) as error:
        return {"status": "base_output_unreadable", "reason": str(error)[:200]}
    chosen = refinement_levels(base_plan)
    if chosen is None:
        return {"status": "plan_has_no_recognised_resolution_parameter"}
    levels = [("base", 1.0, base_values, base_axes, base_end, [])]
    for label, plan, factor in chosen:
        changed = [label]
        status, path = rerun(label, plan, factor=factor)
        if status.get("status") != "succeeded":
            return {"status": f"{label}_run_failed", "reason": (status.get("error") or "")[-200:],
                    "scaled_parameters": changed}
        try:
            values, axes, end = _load(task, path)
        except (ValueError, KeyError, OSError) as error:
            return {"status": f"{label}_output_invalid", "reason": str(error)[:200]}
        levels.append((label, factor, values, axes, end, changed))
    shapes = [tuple(len(axis) for axis in level[3]) for level in levels]
    if len(set(shapes)) < 3:
        return {"status": "returned_grid_did_not_follow_plan_resolution", "grid_shapes": [list(x) for x in shapes]}
    spacing = [float(np.mean([np.mean(np.diff(axis)) for axis in level[3]])) for level in levels]
    order_index = sorted(range(3), key=lambda i: spacing[i])   # finest first
    fine, middle, coarse = order_index
    n_fields = len(task["field_order"])
    coarse_axes = levels[coarse][3]
    mask = _region_mask(problem_id, coarse_axes)
    grid = {i: _on_grid(levels[i][2], levels[i][3], coarse_axes, n_fields) for i in range(3)}
    scale = max(_rms(grid[fine], mask), 1e-300)
    fine_difference = _rms(grid[fine]-grid[middle], mask) / scale
    coarse_difference = _rms(grid[middle]-grid[coarse], mask) / scale
    ratio = math.sqrt(spacing[coarse]/spacing[fine])
    report = {"status": "computed", "levels_fine_to_coarse": [levels[i][0] for i in order_index],
              "grid_shapes_fine_to_coarse": [list(shapes[i]) for i in order_index],
              "mean_spacing_fine_to_coarse": [spacing[i] for i in order_index],
              "relative_difference_fine_vs_middle": fine_difference,
              "relative_difference_middle_vs_coarse": coarse_difference,
              "scaled_parameters": {levels[i][0]: levels[i][5] for i in (1, 2)}}
    if fine_difference > 0 and coarse_difference > 0 and ratio > 1.05:
        order = math.log(coarse_difference/fine_difference) / math.log(ratio)
        report["observed_order"] = order
        if order > 0:
            # Richardson extrapolation on the coarsest grid, then the base level's distance to it.
            extrapolated = grid[fine] + (grid[fine]-grid[middle]) / (ratio**order - 1)
            report["estimated_relative_discretization_error_of_base"] = (
                _rms(grid[0]-extrapolated, mask) / max(_rms(extrapolated, mask), 1e-300))
    if base_end is not None:
        report["interface_positions"] = {level[0]: level[4] for level in levels}
    return report


TIME_KEYS = {"t_final", "final_time", "t_end", "tf", "tmax", "t_max", "end_time", "target_time"}


def shift_time(value, new_time):
    shifted = deepcopy(value)

    def walk(node):
        if isinstance(node, dict):
            for key, item in list(node.items()):
                if str(key).lower() in TIME_KEYS and isinstance(item, (int, float)) and not isinstance(item, bool):
                    node[key] = new_time
                elif str(key).lower() == "t_span" and isinstance(item, list) and len(item) == 2:
                    node[key] = [item[0], new_time]
                else:
                    walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)
    walk(shifted)
    return shifted


def time_direction_residual(problem_id, task, base_dir, base_plan, base_spec, rerun):
    from public_checks import TIME_RESIDUALS, time_residual
    if task.get("target_time") is None:
        return None
    if problem_id not in TIME_RESIDUALS:
        return {"status": "unsupported", "reason": "no public time-residual form for this problem"}
    start, end_time = task["initial_time"], task["target_time"]
    delta = .02 * (end_time - start)
    snapshots = []
    try:
        values, axes, _end = _load(task, base_dir / "solver_output.npz")
    except (ValueError, KeyError, OSError) as error:
        return {"status": "base_output_unreadable", "reason": str(error)[:200]}
    snapshots.append((values, axes))
    for step in (1, 2):
        when = end_time - step*delta
        status, path = rerun(f"time_minus_{step}delta", shift_time(base_plan, when),
                             spec=shift_time(base_spec, when), target=when)
        if status.get("status") != "succeeded":
            return {"status": "earlier_time_run_failed", "reason": (status.get("error") or "")[-200:]}
        shifted_task = {**task, "target_time": when}
        try:
            other, other_axes, _ = _load(shifted_task, path)
        except (ValueError, KeyError, OSError) as error:
            return {"status": "earlier_time_output_invalid", "reason": str(error)[:200]}
        if [len(a) for a in other_axes] != [len(a) for a in axes]:
            other = _on_grid(other, other_axes, axes, len(task["field_order"]))
            other = other if len(task["field_order"]) > 1 else other[0]
        snapshots.append((other, axes))
    return time_residual(problem_id, task, snapshots, delta)


def identical_groups(problem_id, task, outputs, tolerance=1e-6):
    """Group candidates whose outputs agree to `tolerance` (relative RMS on a common grid); keep input order."""
    names = list(outputs)
    distance = _pairwise(problem_id, task, outputs)
    groups, assigned = [], set()
    for name in names:
        if name in assigned:
            continue
        group = [name] + [other for other in names if other not in assigned and other != name
                          and distance.get((name, other), 1.0) <= tolerance]
        assigned.update(group)
        groups.append(group)
    return groups


def _pairwise(problem_id, task, outputs):
    loaded = {}
    for alias, path in outputs.items():
        try:
            loaded[alias] = _load(task, path)
        except (ValueError, KeyError, OSError):
            continue
    if len(loaded) < 2:
        return {}
    dimension = len(task["axes"])
    points = 129 if dimension == 1 else 65 if dimension == 2 else 25
    bounds = [(0.0, 1.0) if task["bounds"][name][1] is None else task["bounds"][name] for name in task["axes"]]
    target = [np.linspace(low, high, points) for low, high in bounds]
    mask = _region_mask(problem_id, target)
    n_fields = len(task["field_order"])
    grids = {alias: _on_grid(values, axes, target, n_fields) for alias, (values, axes, _end) in loaded.items()}
    aliases = sorted(grids)
    distance = {}
    for i, a in enumerate(aliases):
        for b in aliases[i+1:]:
            scale = max(_rms(grids[a], mask), _rms(grids[b], mask), 1e-300)
            distance[a, b] = distance[b, a] = _rms(grids[a]-grids[b], mask) / scale
    return distance


def agreement(problem_id, task, outputs):
    """Pairwise relative differences between candidates on a common grid (code-to-code comparison)."""
    distance = _pairwise(problem_id, task, outputs)
    if not distance:
        return {}
    aliases = sorted({pair[0] for pair in distance})
    report = {}
    for a in aliases:
        others = sorted(distance[a, b] for b in aliases if b != a)
        report[a] = {"other_candidates_compared": len(others),
                     "median_relative_difference_to_others": float(np.median(others)),
                     "min_relative_difference_to_others": float(others[0]),
                     "others_within_1e-3": sum(d <= 1e-3 for d in others),
                     "others_within_1e-2": sum(d <= 1e-2 for d in others),
                     "others_within_1e-1": sum(d <= 1e-1 for d in others)}
    return report


def candidate_evidence(problem_id, task, run_dir, plan, rerun):
    """Per-candidate layers A (sanity, code), B and C. Agreement is added once the pool is known."""
    evidence = {"code_summary": code_summary((run_dir / "solver.py").read_text())}
    try:
        values, axes, _shape, _weights, end = checked_output(task, run_dir / "solver_output.npz")
    except (ValueError, KeyError, OSError) as error:
        return {**evidence, "numerical_diagnostics": {"available": {}, "missing": ["valid_output"],
                                                       "reason": str(error)[:200]}}
    available = {"output_sanity": output_sanity(values),
                 "self_convergence": self_convergence(problem_id, task, run_dir, plan, rerun),
                 "public_problem_checks": run_public_checks(problem_id, task, values, axes, end)}
    spec = json.loads((run_dir / "request.json").read_text())["spec"]
    residual = time_direction_residual(problem_id, task, run_dir, plan, spec, rerun)
    if residual is not None:
        available["time_direction_pde_residual"] = residual
    missing = [name for name, item in available.items() if isinstance(item, dict)
               and item.get("status") not in (None, "computed")]
    return {**evidence, "numerical_diagnostics": {"available": available, "missing": missing}}
