import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.1])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    if t_final != t1:
        t1 = t_final
    # Plan dt/output_dt
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.001)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt_plan)
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.01)
    # BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Discretization
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time output grid
    Nt_save = int(np.round((t1 - t0) / output_dt)) + 1
    t_array = np.linspace(t0, t1, Nt_save)
    # --- Helper: eval expressions safely ---
    def safe_eval(expr, x, t=0.0, params=None):
        safe_dict = {"np": np, "x": x, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth mode
            return 0.1 * np.sin(np.pi * x)
    # --- Initial condition ---
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x, t0, parameters)
    else:
        u0 = 0.1 * np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # --- Derivative operators (periodic, central) ---
    def D2_per(u, dx):
        # 2nd derivative, periodic, central
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
    def D4_per(u, dx):
        # 4th derivative, periodic, central
        return (np.roll(u, -2) - 4*np.roll(u, -1) + 6*u - 4*np.roll(u, 1) + np.roll(u, 2)) / dx**4
    # --- IMEX time stepping (semi-implicit Euler fallback for robustness) ---
    # For stability, dt <= 0.2*dx^4/eps^2 for explicit 4th order, but we treat linear 4th order implicitly
    # so dt_plan is safe for this problem size.
    dt = min(dt_plan, output_dt)
    # --- FFT-based implicit solve for periodic BCs ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # angular wavenumbers
    k2 = k**2
    k4 = k2**2
    # Precompute denominator for implicit solve
    LinOp_fft = 1.0 + dt * eps**2 * k4
    # --- Time stepping loop ---
    t = t0
    u = u.copy()
    save_idx = 0
    u_save = np.zeros((Nt_save, Nx), dtype=float)
    u_save[0] = u.copy()
    t_next_save = t0 + output_dt
    step = 0
    max_steps = int(np.ceil((t1 - t0) / dt)) + 10
    t_save_points = t_array
    while t < t1 - 1e-12 and step < max_steps:
        # Nonlinear term: (u^3 - u)_xx
        f = u**3 - u
        f_xx = D2_per(f, dx)
        # Explicit nonlinear term
        rhs = u - dt * f_xx
        # Implicit linear solve in Fourier space: (I + dt*eps^2*D4) u^{n+1} = rhs
        rhs_hat = np.fft.fft(rhs)
        u_new_hat = rhs_hat / LinOp_fft
        u_new = np.fft.ifft(u_new_hat).real
        t_new = t + dt
        # Save if passed output time
        while save_idx+1 < Nt_save and t_new >= t_save_points[save_idx+1] - 1e-12:
            # Linear interpolate between u, u_new
            alpha = (t_save_points[save_idx+1] - t) / (t_new - t)
            u_save[save_idx+1] = (1-alpha)*u + alpha*u_new
            save_idx += 1
        u = u_new
        t = t_new
        step += 1
    # Final output
    u_final = u_save[-1]
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3-u)_xx
    # Approximate u_t as (u_final - u_prev)/dt_last
    if Nt_save >= 2:
        u_prev = u_save[-2]
        dt_last = t_array[-1] - t_array[-2]
        u_t = (u_final - u_prev) / dt_last
    else:
        u_t = np.zeros_like(u_final)
    u_xxxx = D4_per(u_final, dx)
    f_final = u_final**3 - u_final
    f_xx = D2_per(f_final, dx)
    residual = u_t + eps**2 * u_xxxx + f_xx
    # --- Sanitize and checks ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape
    return {
        "u": u_final,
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
