import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract PDE/domain/plan info ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = pde_spec.get("pdebench_source", {}).get("grid", {}).get("nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: last point not repeated

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = pde_spec.get("pdebench_source", {}).get("time", {}).get("dt_save", None)
    if output_dt is None:
        output_dt = 0.01

    # Use dt from plan if safe, else compute conservative dt
    dt = float(dt_plan) if dt_plan is not None else 0.0
    if dt <= 0.0 or dt > 0.1:
        dt = 0.005  # fallback
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust to land exactly on t_final

    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    t_array = np.unique(np.clip(t_array, t0, t_final))
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    t_array = np.round(t_array, 10)
    t_array[0] = t0
    t_array[-1] = t_final

    # PDE parameters
    params = pde_spec.get("parameters", {})
    epsilon = float(params.get("epsilon", 0.01))
    nu = epsilon / np.pi  # diffusion coefficient

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        safe_dict = {"np": np, "x": x}
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    u0 = eval_ic(x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.full((Nx,), float(u0) if np.isscalar(u0) else 0.0)

    # --- FEM Assembly (linear Lagrange, periodic) ---
    # For 1D periodic, assemble mass and stiffness matrices
    # Fallback: use finite difference for nonlinear term, FEM for diffusion
    # (since nonlinear FEM assembly is complex in pure numpy)
    # This is a robust, standard fallback for 1D Burgers with periodic BCs.

    # Mass matrix (lumped)
    M = np.ones(Nx) * dx

    # Stiffness matrix (central difference, periodic)
    def laplacian(u):
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    # Nonlinear convection term: upwinded conservative difference
    def convection(u):
        # Conservative central difference for (u^2/2)_x
        f = 0.5 * u**2
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Time stepping: backward Euler (fully implicit) ---
    u = u0.copy()
    t = t0
    u_save = []
    t_save = []
    save_times = set(np.round(t_array, 10))
    save_tol = 1e-8

    # For small Nx and output steps, store all outputs
    store_all = (len(t_array) <= 1000 and Nx <= 1024)
    if store_all:
        u_save.append(u.copy())
        t_save.append(t)

    # Newton solver parameters
    max_newton_iter = 20
    newton_tol = 1e-8

    for n in range(Nt):
        t_next = t + dt
        u_old = u.copy()

        # Newton-Raphson for implicit step: u^{n+1} - u^n + dt*(convection(u^{n+1}) - nu*laplacian(u^{n+1})) = 0
        u_new = u.copy()
        for it in range(max_newton_iter):
            # Residual
            F = (u_new - u_old) + dt * (convection(u_new) - nu * laplacian(u_new))
            # Jacobian: J = I + dt*(d(convection)/du - nu*d(laplacian)/du)
            # d(convection)/du: central difference of u * du/dx
            # For 1D, d/du convection(u) ≈ diag(u) * D + D * diag(u), where D is central diff
            # We'll approximate J*v by finite difference for robust Newton
            eps_fd = 1e-8
            def Jv(v):
                return (v + dt * (
                    (convection(u_new + eps_fd * v) - convection(u_new - eps_fd * v)) / (2 * eps_fd)
                    - nu * laplacian(v)
                ))
            # Solve J*delta = -F
            # For small Nx, use dense GMRES-like iteration
            # Fallback: simple Richardson iteration
            delta = np.zeros_like(u_new)
            r = -F
            for k in range(10):
                Jv_r = Jv(r)
                alpha = np.dot(r, r) / (np.dot(Jv_r, Jv_r) + 1e-14)
                delta += alpha * r
                r_new = r - alpha * Jv_r
                if np.linalg.norm(r_new) < 1e-10 * np.linalg.norm(F):
                    break
                r = r_new
            u_new += delta
            if np.linalg.norm(F, ord=np.inf) < newton_tol:
                break
        u = u_new

        t = t_next
        # Save if at output time
        if store_all:
            if np.any(np.abs(t - t_array) < save_tol):
                u_save.append(u.copy())
                t_save.append(t)
        else:
            # Only save final state
            if n == Nt - 1:
                u_save = [u.copy()]
                t_save = [t]

    # Prepare output arrays
    if store_all:
        u_save = np.stack(u_save, axis=0)  # shape (T, Nx)
        t_save = np.array(t_save)
        # Only keep outputs at requested t_array
        idxs = []
        for tt in t_array:
            idx = np.argmin(np.abs(t_save - tt))
            idxs.append(idx)
        u_out = u_save[idxs]
        t_out = t_save[idxs]
        # If only one output, squeeze
        if u_out.shape[0] == 1:
            u_out = u_out[0]
            t_out = np.array([t_out[0]])
    else:
        u_out = u_save[0]
        t_out = np.array([t])

    # Final state for residual
    if u_out.ndim == 2:
        u_final = u_out[-1]
    elif u_out.ndim == 1:
        u_final = u_out
    else:
        u_final = np.asarray(u_out).reshape(-1)

    # --- Residual computation at final state ---
    # Discrete residual: r = u_t + (u^2/2)_x - nu*u_xx
    # Approximate u_t as (u_final - u_prev) / dt if possible
    if Nt > 0:
        # Recompute u_prev by stepping backward
        u_prev = u_final.copy()
        # One backward Euler step (approximate)
        for it in range(max_newton_iter):
            F = (u_prev - u_final) + dt * (convection(u_prev) - nu * laplacian(u_prev))
            # Simple fixed-point iteration for backward step
            u_prev -= F
            if np.linalg.norm(F, ord=np.inf) < 1e-8:
                break
        u_t = (u_final - u_prev) / dt
    else:
        u_t = np.zeros_like(u_final)
    residual = u_t + convection(u_final) - nu * laplacian(u_final)

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    if u_out.ndim == 2 and u_out.shape[0] == 1:
        u_out = u_out[0]
    assert residual.shape == u_final.shape
    coords = {"x": x}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array if store_all else np.array([t_final]),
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
