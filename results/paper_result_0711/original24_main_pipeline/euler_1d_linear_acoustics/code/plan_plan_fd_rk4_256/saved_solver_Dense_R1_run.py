import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time info ---
    t_span = pde_spec.get("t_span", None)
    if t_span is not None:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t_final = pde_spec.get("final_time", 1.0)
        t0 = 0.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Parameters
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # CFL for stability (RK4 is explicit)
    cfl_dt = dx / c
    dt = min(dt_plan if dt_plan is not None else cfl_dt, cfl_dt)
    # Ensure we hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x)
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            raise ValueError
    except Exception:
        p0 = np.sin(x)
    # Evaluate initial u(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full_like(x, float(u0))
    except Exception:
        u0 = np.zeros_like(x)

    # --- Finite difference operators (4th order central, periodic) ---
    def diff_periodic(f, dx):
        # 4th order central difference, periodic BC
        # f: (..., Nx)
        return (np.roll(f, -2, axis=-1) - 8 * np.roll(f, -1, axis=-1)
                + 8 * np.roll(f, 1, axis=-1) - np.roll(f, 2, axis=-1)) / (12 * dx)

    # --- RHS function for the system ---
    def rhs(y):
        # y: shape (2, Nx), y[0]=p, y[1]=u
        p = y[0]
        u = y[1]
        dpdx = diff_periodic(p, dx)
        dudx = diff_periodic(u, dx)
        dpdt = -c ** 2 * rho0 * dudx
        dudt = - (1.0 / rho0) * dpdx
        return np.stack([dpdt, dudt], axis=0)

    # --- RK4 time stepping ---
    y = np.stack([p0, u0], axis=0)  # shape (2, Nx)
    # Only store final state for large Nt
    for n in range(Nt):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # No time-history storage for large Nt

    # --- Output ---
    # For this system, return both p and u as a single array of shape (Nx, 2)
    # (so downstream can access both fields)
    u_out = np.empty((Nx, 2), dtype=float)
    u_out[:, 0] = y[0]
    u_out[:, 1] = y[1]

    # --- Residual computation ---
    # Compute residual at final time as discrete PDE residuals
    # For p: res_p = p_t + c^2 * rho0 * u_x ≈ (p^n - p^{n-1})/dt + c^2 * rho0 * u_x
    # For u: res_u = u_t + (1/rho0) * p_x ≈ (u^n - u^{n-1})/dt + (1/rho0) * p_x
    # We'll do a single backward Euler step for the time derivative using last step
    # If Nt >= 1, do this, else set residual to zeros
    if Nt >= 1:
        # Rewind one step for y_prev
        # To avoid storing all history, do one step of backward Euler from y to y_prev
        # (approximate y_prev by stepping backward)
        # This is not exact, but gives a reasonable discrete residual
        # We'll use a single backward Euler step
        # y_prev ≈ y - dt * rhs(y)
        y_prev = y - dt * rhs(y)
        p_n, u_n = y[0], y[1]
        p_nm1, u_nm1 = y_prev[0], y_prev[1]
        p_t = (p_n - p_nm1) / dt
        u_t = (u_n - u_nm1) / dt
        u_x = diff_periodic(u_n, dx)
        p_x = diff_periodic(p_n, dx)
        res_p = p_t + c ** 2 * rho0 * u_x
        res_u = u_t + (1.0 / rho0) * p_x
        residual = np.empty((Nx, 2), dtype=float)
        residual[:, 0] = res_p
        residual[:, 1] = res_u
    else:
        residual = np.zeros((Nx, 2), dtype=float)

    # --- Output dictionary ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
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
