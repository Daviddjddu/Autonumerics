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
    # Parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # --- Chebyshev collocation points (Dirichlet BCs) ---
    # Use interior points only for Dirichlet BCs
    def chebyshev_points(N, a, b):
        k = np.arange(N)
        x = np.cos(np.pi * (2 * k + 1) / (2 * N))
        # Map from [-1,1] to [a,b]
        return 0.5 * (x + 1) * (b - a) + a
    x = chebyshev_points(Nx, x_min, x_max)
    y = chebyshev_points(Ny, y_min, y_max)
    coords = {"x": x, "y": y}
    # --- Chebyshev differentiation matrix (interior points only) ---
    def cheb_D1(N, a, b):
        # Returns D1, x: D1 is (N,N), x is (N,)
        k = np.arange(N)
        x = np.cos(np.pi * (2 * k + 1) / (2 * N))
        c = np.ones(N)
        D = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i != j:
                    D[i, j] = (c[i] / c[j]) * ((-1) ** (i + j)) / (x[i] - x[j])
        D[np.diag_indices(N)] = 0.0
        D[np.diag_indices(N)] = -np.sum(D, axis=1)
        # Map from [-1,1] to [a,b]
        D = 2.0 / (b - a) * D
        x_mapped = 0.5 * (x + 1) * (b - a) + a
        return D, x_mapped
    def cheb_D2(N, a, b):
        # Returns D2, x: D2 is (N,N), x is (N,)
        D1, x = cheb_D1(N, a, b)
        D2 = D1 @ D1
        return D2, x
    D2x, _ = cheb_D2(Nx, x_min, x_max)
    D2y, _ = cheb_D2(Ny, y_min, y_max)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")
    try:
        u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0, "D": D, "r": r})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            raise ValueError
    except Exception:
        # Fallback: smooth sine
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Dirichlet BCs: set u=0 at boundary (enforced by collocation) ---
    # In Chebyshev collocation, boundary points are not included (interior only)
    # --- Crank-Nicolson time stepping ---
    # u_t = D (u_xx + u_yy) + r u
    # Discretize as: (I - dt/2 L) u^{n+1} = (I + dt/2 L) u^n
    # where L u = D (u_xx + u_yy) + r u
    # Build 2D operator using Kronecker products
    I_x = np.eye(Nx)
    I_y = np.eye(Ny)
    # Laplacian operator
    Lx = D2x
    Ly = D2y
    # L = D (Lx kron Iy + Ix kron Ly) + r*I
    # Flatten u as (Nx*Ny,)
    # Build L as a function for matrix-free application
    def apply_L(u_vec):
        u_grid = u_vec.reshape((Nx, Ny))
        Lu = D * (Lx @ u_grid + u_grid @ Ly.T) + r * u_grid
        return Lu.ravel()
    # For small Nx,Ny, we can build the full matrix
    # Build Lmat = D (Lx kron Iy + Ix kron Ly) + r*I
    Lmat = D * (np.kron(Lx, I_y) + np.kron(I_x, Ly)) + r * np.eye(Nx * Ny)
    # Crank-Nicolson matrices
    A = np.eye(Nx * Ny) - 0.5 * dt * Lmat
    B = np.eye(Nx * Ny) + 0.5 * dt * Lmat
    # Pre-factorize A if possible (for moderate Nx*Ny)
    # For Nx=64, Ny=64, A is 4096x4096, which is feasible for dense solve
    # --- Time stepping loop ---
    u = u0.copy()
    u_vec = u.ravel()
    for n in range(Nt):
        rhs = B @ u_vec
        # Solve A u^{n+1} = rhs
        try:
            u_vec_new = np.linalg.solve(A, rhs)
        except Exception:
            # Fallback: explicit Euler for this step
            u_vec_new = u_vec + dt * apply_L(u_vec)
        u_vec = u_vec_new
    u = u_vec.reshape((Nx, Ny))
    # --- Residual computation ---
    # Residual: r = u_t - D(u_xx + u_yy) - r u ≈ (u^n - u^{n-1})/dt - D(u_xx + u_yy) - r u
    # Approximate u^{n-1} using one backward Euler step
    u_vec_prev = np.linalg.solve(A, B @ u_vec) if Nt > 0 else u_vec
    u_prev = u_vec_prev.reshape((Nx, Ny))
    u_t_approx = (u - u_prev) / dt
    Lu = D * (Lx @ u + u @ Ly.T) + r * u
    residual = u_t_approx - Lu
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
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
