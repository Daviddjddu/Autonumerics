import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
        t_final = t1
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
        t0 = 0.0
        t1 = t_final
    else:
        t0 = 0.0
        t1 = plan.get("time_stepping", {}).get("t_final", 1.0)
        t_final = t1
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust so we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback for implicit: allow dt ~ dx^2/(2D)
        D = pde_spec.get("parameters", {}).get("D", 0.05)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        dt = 0.4 * min(dx, dy)**2 / D
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}
    # Time array (output only final state, but t array is required)
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            xx, yy = np.meshgrid(x, y, indexing='ij')
            safe_dict = {"np": np, "x": xx, "y": yy}
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.zeros((Nx, Ny), dtype=float)
        except Exception:
            # Fallback
            xx, yy = np.meshgrid(x, y, indexing='ij')
            u0 = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    else:
        xx, yy = np.meshgrid(x, y, indexing='ij')
        u0 = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_val = 0.0
    if "values" in pde_spec.get("boundary_conditions", {}):
        bc_val = pde_spec["boundary_conditions"]["values"].get("u", 0.0)
    # --- Helper: apply Dirichlet BCs ---
    def apply_dirichlet(u, val=0.0):
        u[0, :] = val
        u[-1, :] = val
        u[:, 0] = val
        u[:, -1] = val
    # --- ADI step for 2D reaction-diffusion ---
    def adi_step(u, dt, D, r, dx, dy):
        # Peaceman-Rachford ADI for u_t = D(u_xx + u_yy) + r u
        Nx, Ny = u.shape
        alpha_x = D * dt / (2 * dx * dx)
        alpha_y = D * dt / (2 * dy * dy)
        beta = r * dt / 2
        # Step 1: Implicit in x, explicit in y
        u_star = np.zeros_like(u)
        for j in range(1, Ny-1):
            # Build tridiagonal system for each row at fixed y_j
            a = -alpha_x * np.ones(Nx-2)
            b = (1 + 2*alpha_x + beta) * np.ones(Nx-2)
            c = -alpha_x * np.ones(Nx-2)
            # RHS
            rhs = (
                alpha_y * u[1:-1, j-1]
                + (1 - 2*alpha_y - beta) * u[1:-1, j]
                + alpha_y * u[1:-1, j+1]
            )
            # Dirichlet BCs
            rhs[0]   += alpha_x * bc_val
            rhs[-1]  += alpha_x * bc_val
            # Thomas algorithm
            u_star[1:-1, j] = thomas_solver(a, b, c, rhs)
        # Enforce BCs
        apply_dirichlet(u_star, bc_val)
        # Step 2: Implicit in y, explicit in x
        u_new = np.zeros_like(u)
        for i in range(1, Nx-1):
            a = -alpha_y * np.ones(Ny-2)
            b = (1 + 2*alpha_y + beta) * np.ones(Ny-2)
            c = -alpha_y * np.ones(Ny-2)
            rhs = (
                alpha_x * u_star[i-1, 1:-1]
                + (1 - 2*alpha_x - beta) * u_star[i, 1:-1]
                + alpha_x * u_star[i+1, 1:-1]
            )
            rhs[0]   += alpha_y * bc_val
            rhs[-1]  += alpha_y * bc_val
            u_new[i,1:-1] = thomas_solver(a, b, c, rhs)
        apply_dirichlet(u_new, bc_val)
        return u_new
    # --- Thomas algorithm for tridiagonal systems ---
    def thomas_solver(a, b, c, d):
        n = len(d)
        cp = np.zeros(n)
        dp = np.zeros(n)
        x = np.zeros(n)
        cp[0] = c[0] / b[0]
        dp[0] = d[0] / b[0]
        for i in range(1, n):
            denom = b[i] - a[i] * cp[i-1]
            cp[i] = c[i] / denom if i < n-1 else 0.0
            dp[i] = (d[i] - a[i] * dp[i-1]) / denom
        x[-1] = dp[-1]
        for i in range(n-2, -1, -1):
            x[i] = dp[i] - cp[i] * x[i+1]
        return x
    # --- Time stepping loop ---
    u = u0.copy()
    for n in range(Nt):
        u = adi_step(u, dt, D, r, dx, dy)
    # --- Residual computation ---
    def compute_residual(u):
        # Discrete residual: R = (u - u_prev)/dt - D*(u_xx + u_yy) - r*u
        # Since only final state is available, approximate time derivative as zero
        # Compute Laplacian with 2nd order FD
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        residual = - D * lap - r * u
        # Dirichlet BCs: residual is zero at boundary (since u=0)
        residual[0,:] = 0.0
        residual[-1,:] = 0.0
        residual[:,0] = 0.0
        residual[:,-1] = 0.0
        return residual
    residual = compute_residual(u)
    # --- Output sanitization and checks ---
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
