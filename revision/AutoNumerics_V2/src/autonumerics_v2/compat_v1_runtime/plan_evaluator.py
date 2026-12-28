import math
from typing import Any


def _as_float(value: Any) -> float | None:
    try:
        if value in (None, "", "null"):
            return None
        return float(value)
    except Exception:
        return None


def _as_int(value: Any) -> int | None:
    try:
        if value in (None, "", "null"):
            return None
        return int(value)
    except Exception:
        return None


def _domain_spacings_from_plan(pde_spec: dict[str, Any], plan: dict[str, Any]) -> dict[str, float]:
    domain = (pde_spec.get("domain", {}) or {}).get("bounds", {})
    spatial = plan.get("spatial_discretization", {}) or {}
    axis_map = {"x": "Nx", "y": "Ny", "z": "Nz"}
    spacings: dict[str, float] = {}
    for axis, nkey in axis_map.items():
        bounds = domain.get(axis)
        n = _as_int(spatial.get(nkey))
        if isinstance(bounds, list) and len(bounds) == 2 and n and n > 1:
            try:
                spacings[axis] = abs(float(bounds[1]) - float(bounds[0])) / n
            except Exception:
                pass
    return spacings


def _numeric_parameter_scale(pde_spec: dict[str, Any], keywords: tuple[str, ...]) -> float:
    params = pde_spec.get("parameters", {}) or {}
    values: list[float] = []
    if isinstance(params, dict):
        for key, value in params.items():
            key_l = str(key).lower()
            if any(tok in key_l for tok in keywords):
                val = _as_float(value)
                if val is not None and math.isfinite(val):
                    values.append(abs(val))
    return max(values) if values else 1.0


def _extract_text(pde_spec: dict[str, Any], plan: dict[str, Any]) -> str:
    bc = pde_spec.get("boundary_conditions", {}) or {}
    return " ".join(
        str(item).lower()
        for item in (
            pde_spec.get("id", ""),
            pde_spec.get("family", ""),
            pde_spec.get("equation_type", ""),
            pde_spec.get("governing_equation", ""),
            pde_spec.get("description", ""),
            bc.get("type", bc) if isinstance(bc, dict) else bc,
            plan.get("description", ""),
            plan.get("literature_reference", ""),
        )
    )


def _cost_score(spatial: dict[str, Any], time_cfg: dict[str, Any], dim: int, mode: str, scheme: str) -> tuple[int, list[str]]:
    notes: list[str] = []
    n_vals = [_as_int(spatial.get(key)) for key in ("Nx", "Ny", "Nz")]
    active = [n for n in n_vals[: max(1, min(dim, 3))] if n is not None]
    if not active:
        return 60, ["Grid size is underspecified, so runtime and memory cost are uncertain."]

    grid_points = 1
    for n in active:
        grid_points *= max(1, n)
    nt = _as_int(time_cfg.get("Nt")) or 1
    snapshot_burden = grid_points * nt

    score = 100
    if grid_points > 2_000_000:
        score -= 45
        notes.append("Very large spatial grid may create substantial memory/runtime burden.")
    elif grid_points > 500_000:
        score -= 25
        notes.append("Large spatial grid may be expensive.")
    elif grid_points < 2_000 and dim >= 2:
        score -= 8
        notes.append("Grid is cheap but may be too coarse for multidimensional accuracy.")

    if snapshot_burden > 100_000_000:
        score -= 35
        notes.append("Storing all time snapshots may be memory-heavy; prefer sparse snapshot storage.")
    elif snapshot_burden > 20_000_000:
        score -= 18
        notes.append("Time-history storage may be expensive; consider saving only diagnostics/final state.")

    if mode == "implicit" and dim >= 2 and grid_points > 200_000:
        score -= 15
        notes.append("Large multidimensional implicit solve may require sparse/iterative linear algebra.")
    if "spectral" in scheme and grid_points > 1_000_000:
        score -= 10
        notes.append("Large spectral grid may have high transform/storage cost.")

    return max(0, min(100, score)), notes


def evaluate_plan(pde_spec: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    spatial = plan.get("spatial_discretization", {}) or {}
    time_cfg = plan.get("time_stepping", {}) or {}
    scheme = str(spatial.get("scheme", "")).lower()
    spatial_method_text = " ".join(
        (
            scheme,
            str(spatial.get("extra_parameters", "")).lower(),
            str(plan.get("description", "")).lower(),
        )
    )
    method = str(time_cfg.get("method", "")).lower()
    mode = str(time_cfg.get("explicit_or_implicit", "")).lower()
    dt = _as_float(time_cfg.get("dt"))

    dim = int(pde_spec.get("dimension", pde_spec.get("spatial_dimension", 1)) or 1)
    order = int(pde_spec.get("order", 2) or 2)
    time_dependent = bool(pde_spec.get("time_dependent", False))
    stiff = bool(pde_spec.get("stiff", False))
    text = _extract_text(pde_spec, plan)

    transport_like = any(tok in text for tok in ("advection", "transport", "burgers", "hyperbolic", "flux"))
    diffusion_like = any(tok in text for tok in ("diffusion", "heat", "parabolic", "viscous", "reaction-diffusion"))
    elliptic_like = any(tok in text for tok in ("poisson", "laplace", "elliptic", "darcy", "stokes"))
    high_order = order >= 4 or any(tok in text for tok in ("cahn-hilliard", "kuramoto", "korteweg", "biharmonic"))
    periodic = "periodic" in text
    dirichlet = "dirichlet" in text
    irregular_domain = any(tok in text for tok in ("disk", "circle", "annulus", "sphere", "irregular", "curved"))

    red_flags: list[str] = []
    recommended_changes: list[str] = []
    reasoning: list[str] = []
    stability_proxies: dict[str, Any] = {}

    operator_score = 100
    stability_score = 100
    geometry_score = 100
    resolution_score = 100

    if time_dependent and method in ("", "none", "null"):
        red_flags.append("Time-dependent PDE has no concrete time integrator.")
        recommended_changes.append("Specify an appropriate time-stepping method and timestep.")
        operator_score -= 45
        stability_score -= 35
    if not time_dependent and method not in ("", "none", "null"):
        red_flags.append("Steady problem includes unnecessary time stepping.")
        recommended_changes.append("Use a steady linear/nonlinear solve instead of pseudo-time stepping unless justified.")
        operator_score -= 35

    if elliptic_like and not time_dependent and any(tok in method for tok in ("rk", "euler", "crank", "bdf")):
        red_flags.append("Elliptic-looking steady problem is paired with an evolution integrator.")
        operator_score -= 30
    if diffusion_like and mode == "explicit":
        red_flags.append("Explicit time stepping for diffusion-like dynamics is stability-restrictive.")
        recommended_changes.append("Use implicit, Crank-Nicolson, ADI, IMEX, or reduce dt substantially.")
        stability_score -= 30
    if stiff and mode == "explicit":
        red_flags.append("Explicit stepping is risky for a stiff problem.")
        recommended_changes.append("Use IMEX, BDF, ETD, ADI, or fully implicit stepping.")
        stability_score -= 40
    if high_order and mode == "explicit":
        red_flags.append("Explicit stepping for a high-order operator is vulnerable to severe timestep restrictions.")
        recommended_changes.append("Use semi-implicit, IMEX, ETD, or spectral implicit treatment.")
        stability_score -= 28
    if transport_like and mode == "explicit" and not any(
        tok in spatial_method_text
        for tok in ("finite_volume", "finite volume", "upwind", "weno", "tvd", "godunov")
    ):
        red_flags.append("Transport-like PDE lacks a clearly upwind/conservative/shock-capturing discretization.")
        recommended_changes.append("Use upwind finite volume, TVD, WENO, Godunov, or a limiter-based method.")
        stability_score -= 25
        operator_score -= 10
    if transport_like and "central" in (spatial_method_text + " " + method) and mode == "explicit":
        red_flags.append("Explicit centered transport discretization may oscillate.")
        recommended_changes.append("Add numerical flux/limiter or switch to upwind/WENO/TVD reconstruction.")
        stability_score -= 22

    if periodic and "spectral" in scheme:
        reasoning.append("Periodic boundary conditions are compatible with spectral discretization.")
    if periodic and irregular_domain and "spectral" in scheme:
        red_flags.append("Global spectral discretization may conflict with a curved/irregular periodic domain.")
        geometry_score -= 20
    if irregular_domain and any(tok in scheme for tok in ("finite_difference", "spectral")) and "mapped" not in scheme:
        red_flags.append("Curved or irregular domain may not be well represented by a plain Cartesian discretization.")
        recommended_changes.append("Use FEM, finite volume on a fitted mesh, immersed boundary, or mapped coordinates.")
        geometry_score -= 35
    if dirichlet and "fourier" in scheme:
        red_flags.append("Fourier-style spectral basis is usually incompatible with non-periodic Dirichlet boundaries.")
        recommended_changes.append("Use finite differences, FEM, Chebyshev/sine basis, or boundary-adapted spectral methods.")
        geometry_score -= 30

    spacings = _domain_spacings_from_plan(pde_spec, plan)
    min_dx = min(spacings.values()) if spacings else None
    if not spacings:
        red_flags.append("Grid spacing cannot be inferred from the plan/domain.")
        recommended_changes.append("Specify Nx/Ny/Nz and domain bounds so stability proxies can be checked.")
        resolution_score -= 20

    n_vals = [_as_int(spatial.get(key)) for key in ("Nx", "Ny", "Nz")]
    active_n = [n for n in n_vals[: max(1, min(dim, 3))] if n is not None]
    if active_n:
        min_n = min(active_n)
        if min_n < 24 and dim >= 2:
            red_flags.append("Grid resolution appears low for a multidimensional PDE.")
            recommended_changes.append("Increase spatial resolution or justify the coarse grid with convergence checks.")
            resolution_score -= 25
        elif min_n < 48 and (transport_like or high_order):
            red_flags.append("Resolution may be marginal for sharp gradients, waves, or high-order dynamics.")
            recommended_changes.append("Increase resolution or use adaptive/shock-capturing discretization.")
            resolution_score -= 18
    else:
        resolution_score -= 25

    if time_dependent and dt is None:
        red_flags.append("Timestep dt is missing.")
        recommended_changes.append("Specify dt or derive it from a documented CFL/stability proxy.")
        stability_score -= 20
    elif time_dependent and min_dx is not None and dt is not None and mode == "explicit":
        if diffusion_like:
            diff_coeff = _numeric_parameter_scale(pde_spec, ("nu", "diff", "kappa", "alpha", "visc"))
            diffusion_ratio = dt * diff_coeff * max(dim, 1) / max(min_dx**2, 1e-12)
            stability_proxies["diffusion_ratio_dt_k_d_over_dx2"] = diffusion_ratio
            if diffusion_ratio > 0.5:
                red_flags.append("Explicit diffusion proxy exceeds a conservative parabolic stability scale.")
                recommended_changes.append("Reduce dt, use implicit/ADI/Crank-Nicolson, or use IMEX splitting.")
                stability_score -= 42
            elif diffusion_ratio > 0.25:
                red_flags.append("Explicit diffusion proxy is near a restrictive parabolic stability scale.")
                recommended_changes.append("Reduce dt or use a more stable implicit/semi-implicit method.")
                stability_score -= 18
        if transport_like:
            speed = _numeric_parameter_scale(pde_spec, ("speed", "velocity", "advection", "c", "u"))
            cfl = dt * speed / max(min_dx, 1e-12)
            stability_proxies["transport_cfl_dt_a_over_dx"] = cfl
            if cfl > 1.0:
                red_flags.append("Transport CFL proxy exceeds 1 for an explicit method.")
                recommended_changes.append("Reduce dt or use a CFL-aware upwind/TVD/WENO method.")
                stability_score -= 35
            elif cfl > 0.8:
                red_flags.append("Transport CFL proxy is close to the explicit stability limit.")
                recommended_changes.append("Reduce dt margin or document the method-specific CFL limit.")
                stability_score -= 14

    cost_score, cost_notes = _cost_score(spatial, time_cfg, dim, mode, scheme)
    recommended_changes.extend(note for note in cost_notes if "prefer" in note.lower() or "consider" in note.lower())
    reasoning.extend(cost_notes)

    if diffusion_like and dim >= 2 and method == "adi":
        reasoning.append("ADI is a reasonable multidimensional diffusion strategy.")
    if stiff and any(tok in method for tok in ("imex", "bdf", "implicit", "adi", "etd")):
        reasoning.append("The time integrator is aligned with stiffness handling.")
    if transport_like and any(
        tok in spatial_method_text
        for tok in ("finite_volume", "finite volume", "upwind", "weno", "tvd", "godunov")
    ):
        reasoning.append("The spatial discretization is compatible with transport/shock-capturing needs.")

    stability_score = max(0, min(100, stability_score))
    geometry_score = max(0, min(100, geometry_score))
    resolution_score = max(0, min(100, resolution_score))
    operator_score = max(0, min(100, operator_score))
    cost_score = max(0, min(100, cost_score))
    total_score = round(
        0.35 * stability_score
        + 0.2 * geometry_score
        + 0.2 * resolution_score
        + 0.15 * cost_score
        + 0.1 * operator_score,
        2,
    )

    severe = stability_score < 45 or geometry_score < 45 or operator_score < 45
    if severe or total_score < 50:
        verdict = "reject"
    elif red_flags or recommended_changes or total_score < 82:
        verdict = "accept_with_modification"
    else:
        verdict = "accept"

    if not reasoning:
        reasoning.append("No major structural incompatibility was detected by the pre-execution evaluator.")

    return {
        "plan_id": plan.get("plan_id"),
        "verdict": verdict,
        "total_score": total_score,
        "stability_score": stability_score,
        "geometry_score": geometry_score,
        "resolution_score": resolution_score,
        "cost_score": cost_score,
        "red_flags": list(dict.fromkeys(red_flags)),
        "recommended_changes": list(dict.fromkeys(recommended_changes)),
        "reasoning_summary": " ".join(reasoning[:4]),
        "operator_compatibility_score": operator_score,
        "stability_proxies": stability_proxies,
    }


def evaluate_plans(pde_spec: dict[str, Any], plans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [evaluate_plan(pde_spec, plan) for plan in plans]


def summarize_plan_evaluations(evaluations: list[dict[str, Any]], selected_plan_id: str | None = None) -> dict[str, Any]:
    counts = {"accept": 0, "accept_with_modification": 0, "reject": 0}
    for item in evaluations:
        verdict = item.get("verdict")
        if verdict in counts:
            counts[verdict] += 1
    selected = next((item for item in evaluations if item.get("plan_id") == selected_plan_id), None)
    return {
        "counts": counts,
        "selected_plan_evaluation": selected,
        "all_plan_evaluations": evaluations,
    }


def stability_view(evaluation: dict[str, Any]) -> dict[str, Any]:
    score = float(evaluation.get("stability_score") or 0)
    if evaluation.get("verdict") == "reject" or score < 55:
        label = "high_risk"
    elif score < 80:
        label = "moderate_risk"
    else:
        label = "low_risk"
    return {
        "plan_id": evaluation.get("plan_id"),
        "stability_score": score,
        "stability_label": label,
        "strengths": [evaluation.get("reasoning_summary", "")],
        "issues": evaluation.get("red_flags", []),
    }
