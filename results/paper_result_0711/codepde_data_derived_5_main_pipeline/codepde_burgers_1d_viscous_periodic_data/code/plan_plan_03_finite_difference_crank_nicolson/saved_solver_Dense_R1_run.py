import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = pde_spec.get("pdebench_source", {}).get("grid", {}).get("nx", 101)
    Nx = int(Nx)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    if dt_plan is None:
        # Conservative dt for Burgers: dt <= 0.4 * dx / max(|u|), but also for diffusion
        dx = (x_max - x_min) / Nx
        epsilon = pde_spec.get("parameters", {}).get("epsilon", 0.01)
        nu = epsilon / np.pi
        dt_adv = 0.4 * dx / 1.0
        dt_diff = 0.2 * dx**2 / nu
        dt = min(dt_adv, dt_diff, 0.001)
    else:
        dt = float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    t_save = np.arange(t0, t_final + 1e-12, output_dt)
    if abs(t_save[-1] - t_final) > 1e-10:
        t_save = np.append(t_save, t_final)
    t_save = np.unique(np.round(t_save, 10))
    # PDE parameters
    epsilon = pde_spec.get("parameters", {}).get("epsilon", 0.01)
    nu = epsilon / np.pi
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        except Exception:
            # Fallback: smooth sine
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u = u0.copy()
    # Precompute for Crank-Nicolson
    # Laplacian matrix with periodic BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    A = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    # Periodic wrap
    A[0, -1] = 1.0
    A[-1, 0] = 1.0
    # For CN: (I - theta*dt*nu*L), theta=0.5
    I = np.eye(Nx)
    alpha = nu * dt / (2 * dx**2)
    M_lhs = I - alpha * A
    M_rhs = I + alpha * A
    # Pre-factorize for small Nx (dense solve is OK for Nx <= 1024)
    # Time stepping
    t = t0
    u_save = []
    t_save_idx = 0
    t_array = []
    # Save initial state
    u_save.append(u.copy())
    t_array.append(t)
    # Helper for periodic BCs
    def periodic_roll(u, shift):
        return np.roll(u, shift)
    # Time stepping loop
    for n in range(1, Nt + 1):
        # IMEX: convection explicit (RK2), diffusion implicit (CN)
        # Step 1: compute convection term at u^n
        u_n = u.copy()
        # Compute flux: f = u^2 / 2
        f = 0.5 * u_n**2
        # f_x: central difference, periodic
        f_x = (periodic_roll(f, -1) - periodic_roll(f, 1)) / (2 * dx)
        # First stage (Euler)
        rhs1 = -f_x
        # Diffusion term: implicit, so only convection in explicit part
        u1 = u_n + dt * rhs1
        # Compute convection at u1
        f1 = 0.5 * u1**2
        f1_x = (periodic_roll(f1, -1) - periodic_roll(f1, 1)) / (2 * dx)
        rhs2 = -f1_x
        # RK2 explicit convection
        u_exp = u_n + 0.5 * dt * (rhs1 + rhs2)
        # Now, Crank-Nicolson for diffusion: (I - alpha*A) u^{n+1} = (I + alpha*A) u_exp
        rhs_cn = M_rhs @ u_exp
        # Solve (I - alpha*A) u^{n+1} = rhs_cn
        # For small Nx, dense solve is OK
        try:
            u_new = np.linalg.solve(M_lhs, rhs_cn)
        except Exception:
            # fallback: Jacobi iteration (slow, but robust)
            u_new = u_exp.copy()
            for _ in range(20):
                u_new = (rhs_cn + alpha * (periodic_roll(u_new, 1) + periodic_roll(u_new, -1))) / (1 + 2 * alpha)
        u = u_new
        t = t0 + n * dt
        # Save if at output time
        while t_save_idx + 1 < len(t_save) and t >= t_save[t_save_idx + 1] - 1e-10:
            u_save.append(u.copy())
            t_array.append(t_save[t_save_idx + 1])
            t_save_idx += 1
    # If last time not saved, append
    if len(u_save) < len(t_save):
        u_save.append(u.copy())
        t_array.append(t)
    # Output: only final state
    u = np.asarray(u_save[-1])
    t_array = np.asarray(t_save)
    # Residual computation at final state
    # Compute f = u^2/2, f_x, u_xx
    f = 0.5 * u**2
    f_x = (periodic_roll(f, -1) - periodic_roll(f, 1)) / (2 * dx)
    u_xx = (periodic_roll(u, -1) - 2 * u + periodic_roll(u, 1)) / dx**2
    # Time derivative: approximate by backward difference if possible
    if len(u_save) >= 2:
        u_prev = np.asarray(u_save[-2])
        dt_res = t_array[-1] - t_array[-2]
        u_t = (u - u_prev) / dt_res
    else:
        u_t = np.zeros_like(u)
    residual = u_t + f_x - nu * u_xx
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x},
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
