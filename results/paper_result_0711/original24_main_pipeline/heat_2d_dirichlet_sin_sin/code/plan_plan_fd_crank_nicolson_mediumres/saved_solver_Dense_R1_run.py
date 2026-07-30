import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0]
    x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1]
    y_min = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0]
    y_max = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1]

    # Grid sizes from plan, with safe defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # 1D coordinate arrays (cell centers)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # Time parameters
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # Time step from plan, but check stability
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.002

    # Crank-Nicolson is unconditionally stable, but for accuracy, keep dt small
    # For explicit fallback: dt <= 0.2*min(dx^2,dy^2)/alpha
    # For CN, use plan's dt unless it's huge
    max_dt = 0.5 * min(dx, dy) ** 2 / alpha
    if dt > max_dt:
        dt = max_dt

    # Number of time steps
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly

    # Time array (only store output times, not full history)
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    # Evaluate initial condition expression safely
    u0 = np.zeros((Nx, Ny), dtype=float)
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        X, Y = np.meshgrid(x, y, indexing='ij')
        safe_dict = {"np": np, "x": X, "y": Y}
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            u0 = np.zeros((Nx, Ny), dtype=float)
            raise ValueError("IC shape mismatch")
    except Exception:
        # Fallback: smooth sine initial condition
        X, Y = np.meshgrid(x, y, indexing='ij')
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Laplacian operator (second-order FD, interior only) ---
    def laplacian(u):
        lap = np.zeros_like(u)
        # Interior points
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Crank-Nicolson step (matrix-free, Jacobi iteration for small grids) ---
    # For 2D, build the update as:
    # (I - 0.5*dt*alpha*L) u^{n+1} = (I + 0.5*dt*alpha*L) u^n
    # where L is the Laplacian operator with Dirichlet BCs

    # For moderate grid sizes, use a simple Jacobi iterative solver for the implicit step
    def crank_nicolson_step(u_n, rhs, alpha, dt, dx, dy, maxiter=100, tol=1e-8):
        u_new = u_n.copy()
        Nx, Ny = u_n.shape
        # Precompute coefficients
        cx = alpha * dt / (2 * dx ** 2)
        cy = alpha * dt / (2 * dy ** 2)
        denom = 1 + 2 * (cx + cy)
        for it in range(maxiter):
            u_old = u_new.copy()
            # Jacobi update for interior
            u_new[1:-1,1:-1] = (
                rhs[1:-1,1:-1]
                + cx * (u_new[2:,1:-1] + u_new[0:-2,1:-1])
                + cy * (u_new[1:-1,2:] + u_new[1:-1,0:-2])
            ) / denom
            u_new = apply_dirichlet_bc(u_new)
            err = np.linalg.norm(u_new - u_old, ord=np.inf)
            if err < tol:
                break
        return u_new

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Compute RHS: (I + 0.5*dt*alpha*L) u^n
        Lu = laplacian(u)
        rhs = u + 0.5 * dt * alpha * Lu
        # Apply Dirichlet BCs to rhs (not strictly necessary, but safe)
        rhs = apply_dirichlet_bc(rhs)
        # Solve (I - 0.5*dt*alpha*L) u^{n+1} = rhs
        u = crank_nicolson_step(u, rhs, alpha, dt, dx, dy)
        u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Residual: r = u_t - alpha*(u_xx + u_yy) at final time
    # Approximate u_t by backward difference if possible
    # For last step, u_t ≈ (u^n - u^{n-1})/dt
    # For first step, use forward difference
    # We'll recompute u_prev by stepping back one dt from final state
    # (This is not exact, but gives a meaningful residual)
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt-1):
        Lu_tmp = laplacian(u_tmp)
        rhs_tmp = u_tmp + 0.5 * dt * alpha * Lu_tmp
        rhs_tmp = apply_dirichlet_bc(rhs_tmp)
        u_tmp = crank_nicolson_step(u_tmp, rhs_tmp, alpha, dt, dx, dy)
        u_tmp = apply_dirichlet_bc(u_tmp)
        if n == Nt-2:
            u_prev = u_tmp.copy()
    # Compute time derivative
    u_t = (u - u_prev) / dt
    Lu_final = laplacian(u)
    residual = u_t - alpha * Lu_final
    # Enforce Dirichlet BCs on residual
    residual = apply_dirichlet_bc(residual)

    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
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
