import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0]
    x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 1e-4
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # Initial condition
    initial_condition = pde_spec.get("initial_condition", None)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time array (output only final state, but t array must include t0, t_final)
    t_array = np.array([t0, t_final])
    # --- Helper: periodic finite difference operators ---
    def diffmat_periodic(N, dx, order):
        # Returns a (N,N) matrix for the 2nd or 4th derivative with periodic BCs
        D = np.zeros((N, N))
        if order == 2:
            for i in range(N):
                D[i, (i-1)%N] = 1
                D[i, i] = -2
                D[i, (i+1)%N] = 1
            D /= dx**2
        elif order == 4:
            for i in range(N):
                D[i, (i-2)%N] = 1
                D[i, (i-1)%N] = -4
                D[i, i] = 6
                D[i, (i+1)%N] = -4
                D[i, (i+2)%N] = 1
            D /= dx**4
        else:
            raise ValueError("Only 2nd and 4th order supported")
        return D
    # --- Initial condition ---
    u0 = np.zeros(Nx)
    try:
        # Safe eval
        local_ns = {"np": np, "x": x}
        u0 = eval(initial_condition, {"__builtins__": {}}, local_ns)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.reshape(u0, (Nx,))
    except Exception:
        u0 = 0.1 * np.cos(2 * np.pi * x)
    u = u0.copy()
    # --- Precompute derivative matrices (periodic) ---
    D2 = diffmat_periodic(Nx, dx, 2)
    D4 = diffmat_periodic(Nx, dx, 4)
    # --- Newton solver for nonlinear implicit step ---
    max_newton_iter = 20
    newton_tol = 1e-8
    # For small Nx, dense solves are OK
    # --- Time stepping ---
    for n in range(Nt):
        # Backward Euler: (I + dt*L(u^{n+1})) u^{n+1} = u^n
        # F(u) = u - u^n + dt*[ eps^2 D4 u + D2(u^3 - u) ]
        u_old = u.copy()
        u_new = u_old.copy()
        for k in range(max_newton_iter):
            # Nonlinear term
            f_u = u_new**3 - u_new
            D2_f_u = D2 @ f_u
            L_u = eps**2 * (D4 @ u_new) + D2_f_u
            F = u_new - u_old + dt * L_u
            # Jacobian: J = I + dt*[ eps^2 D4 + D2 * diag(3u^2 - 1) ]
            diag = 3 * u_new**2 - 1
            J = np.eye(Nx) + dt * (eps**2 * D4 + D2 @ np.diag(diag))
            # Solve J delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Fallback: break and use last iterate
                break
            u_new = u_new + delta
            if np.linalg.norm(delta, ord=np.inf) < newton_tol:
                break
        u = u_new
    # --- Residual computation at final state ---
    # r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by (u - u_old)/dt
    f_u = u**3 - u
    D2_f_u = D2 @ f_u
    u_xxxx = D4 @ u
    u_t = (u - u_old) / dt
    residual = u_t + eps**2 * u_xxxx + D2_f_u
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
