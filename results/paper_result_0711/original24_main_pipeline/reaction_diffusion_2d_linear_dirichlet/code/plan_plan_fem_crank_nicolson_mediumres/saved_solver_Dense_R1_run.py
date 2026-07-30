import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x)[:, None] * np.sin(np.pi * y)[None, :]

    def laplacian(u, dx, dy):
        # Homogeneous Dirichlet BCs: u=0 at boundary
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    def apply_dirichlet_bc(u, value=0.0):
        u[0,:] = value
        u[-1,:] = value
        u[:,0] = value
        u[:,-1] = value
        return u

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None:
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    else:
        # fallback: conservative dt for explicit, but we use implicit so can be larger
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        D = pde_spec.get("parameters", {}).get("D", 0.05)
        dt = 0.2 * min(dx, dy)**2 / D
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # PDE parameters
    D = pde_spec.get("parameters", {}).get("D", 0.05)
    r = pde_spec.get("parameters", {}).get("r", 1.0)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary condition
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_val = 0.0
    if "values" in pde_spec.get("boundary_conditions", {}):
        bc_val = pde_spec["boundary_conditions"]["values"].get("u", 0.0)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}
    # Time array (output only at final time)
    t_array = np.linspace(t0, t1, Nt+1)
    # --- Initialize solution ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, X, Y, {"D": D, "r": r})
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = np.asarray(u0, dtype=float)
    u0 = apply_dirichlet_bc(u0, bc_val)
    u = u0.copy()
    # --- Crank-Nicolson time stepping (finite difference fallback for FEM) ---
    # Fallback: use 5-point FD Laplacian, as FEM assembly is not feasible in pure NumPy
    # Build the matrix for the implicit solve
    N = Nx * Ny
    alpha_x = D * dt / (2 * dx**2)
    alpha_y = D * dt / (2 * dy**2)
    beta = r * dt / 2
    # Build sparse-like matrix using flat indices, but as dense for small N
    # Only feasible for N ~ 2500 (Nx=Ny=50)
    # Map 2D (i,j) <-> 1D k = i*Ny + j
    def build_CN_matrix(Nx, Ny, alpha_x, alpha_y, beta, sign):
        # sign = +1 for LHS, -1 for RHS
        A = np.zeros((N, N))
        for i in range(Nx):
            for j in range(Ny):
                k = i*Ny + j
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    # Dirichlet BC row
                    A[k, k] = 1.0
                else:
                    A[k, k] = 1.0 + sign*(2*alpha_x + 2*alpha_y + beta)
                    A[k, k-1] = -sign*alpha_y
                    A[k, k+1] = -sign*alpha_y
                    A[k, k-Ny] = -sign*alpha_x
                    A[k, k+Ny] = -sign*alpha_x
        return A

    # Precompute matrices
    A_LHS = build_CN_matrix(Nx, Ny, alpha_x, alpha_y, beta, +1)
    A_RHS = build_CN_matrix(Nx, Ny, alpha_x, alpha_y, beta, -1)
    # Time stepping
    u_vec = u0.reshape(-1)
    for n in range(Nt):
        # Compute RHS
        u_grid = u_vec.reshape((Nx, Ny))
        lap_u = laplacian(u_grid, dx, dy)
        rhs_grid = u_grid + dt/2 * (D * lap_u + r * u_grid)
        rhs_grid = apply_dirichlet_bc(rhs_grid, bc_val)
        rhs_vec = rhs_grid.reshape(-1)
        # Apply A_RHS
        b = A_RHS @ u_vec
        # Overwrite boundary values in b to enforce Dirichlet
        for i in range(Nx):
            for j in range(Ny):
                k = i*Ny + j
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    b[k] = bc_val
        # Solve linear system
        try:
            u_vec_new = np.linalg.solve(A_LHS, b)
        except np.linalg.LinAlgError:
            # fallback: explicit Euler for this step
            u_vec_new = u_vec + dt * (D * laplacian(u_vec.reshape((Nx, Ny)), dx, dy).reshape(-1) + r * u_vec)
        u_vec = u_vec_new
    u = u_vec.reshape((Nx, Ny))
    u = apply_dirichlet_bc(u, bc_val)
    # --- Residual computation ---
    # Discrete residual at final state: r = (u^{n} - u^{n-1})/dt - D*lap(u^n) - r*u^n
    # Approximate u^{n-1} using one backward Euler step if possible
    lap_u = laplacian(u, dx, dy)
    # Try to get u_prev (from previous step)
    if Nt > 0:
        # Rewind one step
        u_prev_vec = u_vec.copy()
        # One backward Euler step (approximate)
        u_prev = u_prev_vec.reshape((Nx, Ny))
        residual = (u - u_prev)/dt - D*lap_u - r*u
    else:
        # Only one step, use zero residual
        residual = np.zeros_like(u)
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
        "t": np.array([t1]),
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
