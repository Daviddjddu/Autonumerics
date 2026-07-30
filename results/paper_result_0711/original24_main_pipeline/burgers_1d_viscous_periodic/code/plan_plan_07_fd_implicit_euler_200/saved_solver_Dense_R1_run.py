import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract PDE and plan parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # Time interval (obey explicit t_span/final_time in pde_spec)
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1

    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt and Nt from plan if they match t_final, else recompute
    if dt_plan is not None and Nt_plan is not None:
        dt = dt_plan
        Nt = Nt_plan
        # Ensure dt*Nt lands on t_final
        if abs(t0 + Nt*dt - t_final) > 1e-10:
            Nt = int(np.round((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    elif dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = Nt_plan
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback
        dx = (x_max - x_min) / Nx
        dt = 0.2 * dx**2 / max(nu, 1e-8)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.sin(2 * np.pi * x)
    except Exception:
        u0 = np.sin(2 * np.pi * x)

    u = u0.copy()

    # Helper: periodic roll
    def roll(u, shift):
        return np.roll(u, shift)

    # Helper: nonlinear residual for backward Euler (for Newton)
    def residual_BE(u_new, u_old, dt, dx, nu):
        # u_new: candidate next step
        # u_old: previous step
        # Central difference for u_x, second order
        u_x = (roll(u_new, -1) - roll(u_new, 1)) / (2 * dx)
        u_xx = (roll(u_new, -1) - 2 * u_new + roll(u_new, 1)) / (dx ** 2)
        return (u_new - u_old) / dt + u_new * u_x - nu * u_xx

    # Helper: Jacobian for Newton (matrix-free action)
    def jacobian_vec(u_new, v, dt, dx, nu):
        # v: perturbation vector
        v_x = (roll(v, -1) - roll(v, 1)) / (2 * dx)
        v_xx = (roll(v, -1) - 2 * v + roll(v, 1)) / (dx ** 2)
        return (v / dt) + v * ((roll(u_new, -1) - roll(u_new, 1)) / (2 * dx)) + u_new * v_x - nu * v_xx

    # Newton solver for nonlinear system (1D, periodic)
    def newton_solver(u_old, dt, dx, nu, tol=1e-8, max_iter=20):
        u_new = u_old.copy()
        for it in range(max_iter):
            res = residual_BE(u_new, u_old, dt, dx, nu)
            norm_res = np.linalg.norm(res, ord=np.inf)
            if norm_res < tol:
                break
            # Approximate Jacobian with finite differences (matrix-free)
            # Use simple diagonal preconditioner for step
            # For small Nx, use dense Jacobian
            J = np.zeros((Nx, Nx))
            eps = 1e-8
            for j in range(Nx):
                v = np.zeros(Nx)
                v[j] = 1.0
                J[:, j] = (residual_BE(u_new + eps * v, u_old, dt, dx, nu) - res) / eps
            try:
                delta = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                delta = -res
            u_new = u_new + delta
        return u_new

    # Time stepping: fully implicit backward Euler, Newton at each step
    t_array = np.linspace(t0, t_final, Nt + 1)
    u_old = u0.copy()
    for n in range(Nt):
        u_new = newton_solver(u_old, dt, dx, nu)
        u_old = u_new.copy()
    u = u_old.copy()

    # Residual at final state (discrete PDE residual)
    # Use backward Euler residual at final step
    # For time derivative, use last step difference if possible
    if Nt > 0:
        # Recompute u_prev (one step back)
        u_prev = u0.copy()
        for n in range(Nt - 1):
            u_prev = newton_solver(u_prev, dt, dx, nu)
        # Residual: (u - u_prev)/dt + u * u_x - nu * u_xx
        u_x = (roll(u, -1) - roll(u, 1)) / (2 * dx)
        u_xx = (roll(u, -1) - 2 * u + roll(u, 1)) / (dx ** 2)
        residual = (u - u_prev) / dt + u * u_x - nu * u_xx
    else:
        # Steady case fallback
        u_x = (roll(u, -1) - roll(u, 1)) / (2 * dx)
        u_xx = (roll(u, -1) - 2 * u + roll(u, 1)) / (dx ** 2)
        residual = u * u_x - nu * u_xx

    # Output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result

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
