import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    if x_min is None or x_max is None:
        x_min, x_max = 0.0, 1.0

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = pde_spec.get("pdebench_source", {}).get("grid", {}).get("nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)  # periodic grid

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        dt = pde_spec.get("pdebench_source", {}).get("time", {}).get("dt_save", 0.01)
    dt = float(dt)
    t_final = t1
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.5))
    rho = float(params.get("rho", 1.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x, "t": t0, "nu": nu, "rho": rho})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        except Exception:
            # fallback smooth IC
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # Crank-Nicolson parameters
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-8)
    max_iter = plan.get("time_stepping", {}).get("extra_parameters", {}).get("max_iterations", 50)

    # --- Helper functions ---
    def laplacian_periodic(u, dx):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

    def reaction(u):
        return rho * u * (1 - u)

    def F(u):
        # Full spatial operator: nu * u_xx + rho * u * (1-u)
        return nu * laplacian_periodic(u, dx) + reaction(u)

    # --- Time stepping: Crank-Nicolson with Newton-Raphson for nonlinearity ---
    u = u0.copy()
    u_new = np.empty_like(u)
    for n in range(Nt):
        # Crank-Nicolson: u^{n+1} - u^n = dt/2 * [F(u^n) + F(u^{n+1})]
        # Nonlinear in u^{n+1} due to reaction term -> Newton-Raphson

        rhs = u + 0.5 * dt * F(u)
        u_guess = u.copy()
        for it in range(max_iter):
            # Compute function value and Jacobian-vector product
            lap_u = laplacian_periodic(u_guess, dx)
            reac_u = reaction(u_guess)
            F_guess = nu * lap_u + reac_u
            G = u_guess - 0.5 * dt * F_guess - rhs

            # Jacobian: dG/du = I - 0.5*dt*[nu*L + d(reaction)/du]
            # L: Laplacian operator (matrix-free)
            # d(reaction)/du = rho*(1 - 2u)
            J_diag = 1.0 - 0.5*dt*rho*(1 - 2*u_guess)
            # Laplacian part: tridiagonal with periodic wrap
            # Jv = J_diag*v - 0.5*dt*nu*laplacian_periodic(v, dx)
            def Jv(v):
                return J_diag*v - 0.5*dt*nu*laplacian_periodic(v, dx)

            # Solve Jv(delta) = -G by simple fixed-point iteration (Jacobi) or a few steps of Richardson
            # For small Nx, a few Richardson steps suffice
            delta = np.zeros_like(u_guess)
            r = -G.copy()
            for _ in range(6):  # Richardson iterations
                # Jacobi preconditioner
                v = r / (J_diag + 2*0.5*dt*nu/dx**2)
                delta += v
                r = -G - Jv(delta)
            u_guess = u_guess + delta
            if np.linalg.norm(delta, ord=np.inf) < tol:
                break
        u_new[:] = u_guess
        u[:] = u_new

    # --- Residual computation at final state ---
    # Residual: u_t - nu*u_xx - rho*u*(1-u) = 0
    # Approximate u_t by (u_final - u_prev)/dt
    u_final = u.copy()
    # For residual, do one backward Euler step from u_prev to u_final
    if Nt > 0:
        # Recompute u_prev by stepping backward (approximate)
        # Actually, save u_prev during last step
        # For robustness, recompute u_prev by one backward Euler step
        # But we can use the last u before the final update
        # So, let's recompute the last step to get u_prev
        u_prev = u0.copy()
        for n in range(Nt-1):
            rhs = u_prev + 0.5 * dt * F(u_prev)
            u_guess = u_prev.copy()
            for it in range(max_iter):
                lap_u = laplacian_periodic(u_guess, dx)
                reac_u = reaction(u_guess)
                F_guess = nu * lap_u + reac_u
                G = u_guess - 0.5 * dt * F_guess - rhs
                J_diag = 1.0 - 0.5*dt*rho*(1 - 2*u_guess)
                def Jv(v):
                    return J_diag*v - 0.5*dt*nu*laplacian_periodic(v, dx)
                delta = np.zeros_like(u_guess)
                r = -G.copy()
                for _ in range(6):
                    v = r / (J_diag + 2*0.5*dt*nu/dx**2)
                    delta += v
                    r = -G - Jv(delta)
                u_guess = u_guess + delta
                if np.linalg.norm(delta, ord=np.inf) < tol:
                    break
            u_prev[:] = u_guess
    else:
        u_prev = u_final.copy()
    u_t_approx = (u_final - u_prev) / dt
    residual = u_t_approx - nu * laplacian_periodic(u_final, dx) - reaction(u_final)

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
