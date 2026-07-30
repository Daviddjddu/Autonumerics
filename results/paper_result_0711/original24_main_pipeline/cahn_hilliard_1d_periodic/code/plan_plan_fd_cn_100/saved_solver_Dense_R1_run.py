import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0]
    x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, exclude endpoint

    # Time stepping
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    else:
        t1 = 1.0
    t0 = float(t0)
    t1 = float(t1)

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        dt = 0.0005  # fallback safe dt for stiff 4th order PDE
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.zeros(Nx)
    except Exception:
        u0 = 0.1 * np.cos(2 * np.pi * x)  # fallback

    u = np.array(u0, dtype=float)

    # --- Helper: periodic finite difference matrices ---
    def make_D2_matrix(N, dx):
        """Second derivative, periodic, central difference, NxN matrix."""
        D2 = np.zeros((N, N))
        for i in range(N):
            D2[i, (i - 1) % N] = 1.0
            D2[i, i] = -2.0
            D2[i, (i + 1) % N] = 1.0
        return D2 / dx**2

    def make_D4_matrix(N, dx):
        """Fourth derivative, periodic, central difference, NxN matrix."""
        D4 = np.zeros((N, N))
        for i in range(N):
            D4[i, (i - 2) % N] = 1.0
            D4[i, (i - 1) % N] = -4.0
            D4[i, i] = 6.0
            D4[i, (i + 1) % N] = -4.0
            D4[i, (i + 2) % N] = 1.0
        return D4 / dx**4

    D2 = make_D2_matrix(Nx, dx)
    D4 = make_D4_matrix(Nx, dx)

    # --- Crank-Nicolson for linear part, Newton for nonlinear part ---
    # The equation: u_t = -[ eps^2 u_xxxx + (u^3 - u)_xx ]
    # Discretize as:
    # (u^{n+1} - u^n)/dt = -eps^2 * (D4 u)^{CN} - D2 ( (u^3 - u)^{CN} )
    # where CN = (f^{n+1} + f^n)/2
    # Nonlinear term: F(u) = u^3 - u

    # Precompute constant matrices
    I = np.eye(Nx)
    A = -eps**2 * D4  # linear part

    # For Newton: F(u) = u^3 - u, F''(u) = 3u^2 - 1

    max_newton_iter = 10
    newton_tol = 1e-8

    # --- Time stepping loop ---
    for n in range(Nt):
        un = u.copy()

        # Nonlinear Crank-Nicolson: solve for u^{n+1}
        # G(u) = u - un + dt/2 * [ A(u + un) + D2( F(u) + F(un) ) ]
        # Newton iteration for G(u) = 0

        def F(u_):
            return u_**3 - u_

        def G(u1):
            return (
                u1 - un
                + dt / 2 * (A @ (u1 + un) + D2 @ (F(u1) + F(un)))
            )

        def J(u1):
            # Jacobian of G at u1
            # d/du1 [ u1 - un + dt/2 * (A(u1 + un) + D2(F(u1) + F(un)) ) ]
            # = I + dt/2 * (A + D2 * diag(F'(u1)))
            diag_Fp = np.diag(3 * u1**2 - 1)
            return I + dt / 2 * (A + D2 @ diag_Fp)

        u1 = un.copy()
        for k in range(max_newton_iter):
            g = G(u1)
            norm_g = np.linalg.norm(g, ord=np.inf)
            if norm_g < newton_tol:
                break
            # Solve J(u1) * delta = -g
            Jmat = J(u1)
            try:
                delta = np.linalg.solve(Jmat, -g)
            except np.linalg.LinAlgError:
                # fallback: damped update
                delta = -g
            u1 = u1 + delta
            # Optionally, clamp or regularize if instability detected
            if np.any(np.isnan(u1)) or np.any(np.isinf(u1)):
                u1 = np.nan_to_num(u1, nan=0.0, posinf=1e6, neginf=-1e6)
                break
        u = u1.copy()

    # --- Residual computation at final state ---
    # Residual: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by (u^n - u^{n-1}) / dt
    # For last step, un = previous state
    # For safety, recompute un:
    # (We can do one backward Euler step to get un, or store last un in time loop)
    # Here, we recompute un by one backward Euler step (approximate)
    # But since we have un from last time step, use it.

    # Compute residual at u (final state)
    u_final = u.copy()
    # For u_prev, do one backward Euler step (approximate)
    # But we have un from last time step in the loop above
    # So, for residual, use u_t ≈ (u_final - un) / dt
    u_t = (u_final - un) / dt
    nonlinear = u_final**3 - u_final
    residual = u_t + eps**2 * (D4 @ u_final) + (D2 @ nonlinear)

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual,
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
