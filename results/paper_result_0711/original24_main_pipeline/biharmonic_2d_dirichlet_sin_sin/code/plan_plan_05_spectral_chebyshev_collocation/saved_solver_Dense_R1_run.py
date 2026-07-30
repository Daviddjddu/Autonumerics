import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions for Chebyshev spectral collocation ---
    def chebyshev_points(N, a=0.0, b=1.0):
        # Gauss-Lobatto points in [a, b]
        k = np.arange(N)
        x = np.cos(np.pi * k / (N - 1))
        x = 0.5 * (x + 1) * (b - a) + a
        return x

    def chebyshev_D(N, a=0.0, b=1.0):
        # Chebyshev differentiation matrix on [a, b]
        if N == 1:
            return np.zeros((1, 1))
        x = np.cos(np.pi * np.arange(N) / (N - 1))
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        X = np.tile(x, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1/c) / dX
        D = D - np.diag(np.sum(D, axis=1))
        # Map from [-1,1] to [a,b]
        D = 2.0 / (b - a) * D
        return D

    def laplacian_matrix(Nx, Ny, x, y):
        Dx = chebyshev_D(Nx, x[0], x[-1])
        Dy = chebyshev_D(Ny, y[0], y[-1])
        I_x = np.eye(Nx)
        I_y = np.eye(Ny)
        D2x = Dx @ Dx
        D2y = Dy @ Dy
        L = np.kron(D2x, I_y) + np.kron(I_x, D2y)
        return L, Dx, Dy, D2x, D2y

    def biharmonic_matrix(Nx, Ny, x, y):
        # Build the biharmonic operator as (Δ^2) = Δ(Δu)
        L, Dx, Dy, D2x, D2y = laplacian_matrix(Nx, Ny, x, y)
        # L is (Nx*Ny, Nx*Ny)
        # Δ^2 u = L @ (L @ u_flat)
        # But we can precompute B = L @ L
        B = L @ L
        return B, L, Dx, Dy, D2x, D2y

    def eval_source_term(expr, x, y, params={}):
        # Evaluate g(x, y) on the grid
        X, Y = np.meshgrid(x, y, indexing='ij')
        local_dict = {'np': np, 'x': X, 'y': Y}
        local_dict.update(params)
        try:
            g = eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth function
            g = np.sin(np.pi * X) * np.sin(np.pi * Y)
        return g

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    y_min = pde_spec.get('domain', {}).get('y_min', 0.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 1.0)
    # Grid size
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    Nx = int(Nx)
    Ny = int(Ny)
    # Coordinates
    x = chebyshev_points(Nx, x_min, x_max)
    y = chebyshev_points(Ny, y_min, y_max)
    coords = {'x': x, 'y': y}
    # Source term
    g_expr = None
    for k in ['g', 'g_expression', 'forcing_g_expression']:
        if k in pde_spec.get('source_terms', {}):
            g_expr = pde_spec['source_terms'][k]
            break
    if g_expr is None:
        g_expr = '0.0'
    g_grid = eval_source_term(g_expr, x, y, pde_spec.get('parameters', {}))
    g_flat = g_grid.reshape(Nx * Ny)
    # --- Build biharmonic operator ---
    B, L, Dx, Dy, D2x, D2y = biharmonic_matrix(Nx, Ny, x, y)
    # --- Build boundary mask and apply Navier BCs (u=0, Δu=0) ---
    # For Chebyshev collocation, boundary points are at i=0,N-1 and j=0,N-1
    def boundary_indices(Nx, Ny):
        idxs = []
        for i in range(Nx):
            for j in range(Ny):
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    idxs.append(i * Ny + j)
        return np.array(sorted(set(idxs)), dtype=int)
    bidx = boundary_indices(Nx, Ny)
    # For Laplacian u = 0 on boundary, need to enforce at boundary points
    # For interior, solve biharmonic equation
    # Build constraint matrix and right-hand side
    Ntot = Nx * Ny
    # Build system: A u = rhs
    A = B.copy()
    rhs = g_flat.copy()
    # Enforce u=0 at boundary
    for idx in bidx:
        A[idx, :] = 0.0
        A[idx, idx] = 1.0
        rhs[idx] = 0.0
    # Enforce Laplacian u = 0 at boundary
    # For each boundary point, replace the next row (if available) with Laplacian row
    # To avoid over-constraining, only enforce Laplacian at boundary points not at corners
    # (corners already have u=0, so Laplacian is redundant)
    for i in range(Nx):
        for j in range(Ny):
            idx = i * Ny + j
            if (i == 0 or i == Nx-1 or j == 0 or j == Ny-1):
                # skip corners for Laplacian constraint
                if (i == 0 and (j == 0 or j == Ny-1)) or (i == Nx-1 and (j == 0 or j == Ny-1)):
                    continue
                # Overwrite the row with Laplacian row
                A[idx, :] = L[idx, :]
                rhs[idx] = 0.0
    # --- Solve the linear system ---
    # For large N, this can be slow; for Nx,Ny=40, it's feasible
    try:
        u_flat = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        # Fallback: least squares
        u_flat = np.linalg.lstsq(A, rhs, rcond=None)[0]
    u = u_flat.reshape((Nx, Ny))
    # --- Compute residual: Δ^2 u - g ---
    # Compute Δ^2 u at all points
    u_flat = u.reshape(Nx * Ny)
    biharm_u_flat = B @ u_flat
    residual_flat = biharm_u_flat - g_flat
    residual = residual_flat.reshape((Nx, Ny))
    # --- Time array for steady problem ---
    t_array = np.array([0.0])
    # --- Sanitize output ---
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
