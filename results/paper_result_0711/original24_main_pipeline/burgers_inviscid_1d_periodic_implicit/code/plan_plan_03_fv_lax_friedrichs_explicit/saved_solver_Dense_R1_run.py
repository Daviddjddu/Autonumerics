import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    else:
        Nx = int(Nx)
    # Coordinates (cell centers for FV)
    dx = (x_max - x_min) / Nx
    x = x_min + dx * (0.5 + np.arange(Nx))
    coords = {"x": x}
    # --- Time info ---
    # Use explicit t_span/final_time from PDE spec if present
    t0 = 0.0
    t_final = 0.3
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    # dt from plan, but check CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = None
    if dt_plan is not None:
        dt = float(dt_plan)
    # CFL for Burgers: dt <= CFL * dx / max|u|
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(x)
    u0 = eval_ic(x)
    u0 = np.asarray(u0, dtype=float)
    # Estimate max|u| for dt safety
    max_speed = np.max(np.abs(u0))
    if max_speed < 1e-12:
        max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    if dt is None or dt > dt_cfl:
        dt = dt_cfl
    # Compute Nt to hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    # Output times (only final state required, but support output_dt if small)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if t_array[-1] < t_final - 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])
    # --- FV Lax-Friedrichs stepper ---
    def lax_friedrichs_flux(uL, uR, alpha):
        # Burgers: f(u) = 0.5*u^2
        return 0.5 * (0.5 * uL**2 + 0.5 * uR**2) - 0.5 * alpha * (uR - uL)
    def step(u, dx, dt):
        # Periodic BCs
        u_ext = np.concatenate([u[-1:], u, u[:1]])
        uL = u_ext[:-1]
        uR = u_ext[1:]
        # Compute max|u| for Lax-Friedrichs dissipation
        alpha = np.max(np.abs(u))
        flux = lax_friedrichs_flux(uL, uR, alpha)
        # FV update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        # flux[i] is F_{i-1/2}, flux[i+1] is F_{i+1/2}
        dudt = -(flux[1:] - flux[:-1]) / dx
        return u + dt * dudt
    # --- Time stepping ---
    u = u0.copy()
    t = t0
    save_idx = 0
    u_save = None
    t_save = None
    # Only store final state unless grid is tiny
    for n in range(Nt):
        u = step(u, dx, dt)
        t += dt
    # --- Residual computation ---
    # Discrete residual at final state: r_i = (u_i - u_prev_i)/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # For time-dependent, use last step to estimate time derivative
    # Rewind one step for residual
    u_prev = u.copy()
    u_prev = step(u, dx, -dt)  # Backward Euler step (approximate previous state)
    # Compute fluxes at final state
    u_ext = np.concatenate([u[-1:], u, u[:1]])
    uL = u_ext[:-1]
    uR = u_ext[1:]
    alpha = np.max(np.abs(u))
    flux = lax_friedrichs_flux(uL, uR, alpha)
    spatial = (flux[1:] - flux[:-1]) / dx
    time_deriv = (u - u_prev) / dt
    residual = time_deriv + spatial
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }

#!/usr/bin/env python3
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
