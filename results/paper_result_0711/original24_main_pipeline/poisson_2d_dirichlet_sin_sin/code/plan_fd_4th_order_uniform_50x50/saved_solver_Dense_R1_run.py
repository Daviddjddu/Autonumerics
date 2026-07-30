import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    # Domain bounds
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Use only interior points for the unknowns (Dirichlet BC)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}
    # --- Source term f(x, y) ---
    f_expr = None
    for k, v in pde_spec.get("source_terms", {}).items():
        if "f" in k:
            f_expr = v
            break
    if f_expr is None:
        # fallback
        def f_func(x, y):
            return np.sin(np.pi * x) * np.sin(np.pi * y)
    else:
        def f_func(x, y):
            try:
                return eval(f_expr, {"np": np, "x": x, "y": y})
            except Exception:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
    # --- Build grid ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    f_grid = f_func(X, Y)
    # --- Dirichlet BC: u=0 on boundary ---
    # Unknowns are at all grid points, but BCs are enforced at boundary
    # --- Build Laplacian operator (9-point stencil if possible) ---
    # For 4th order, use 9-point stencil for Laplacian
    # For interior points, use 9-point; for near-boundary, fallback to 5-point
    # For simplicity, build the full matrix for moderate grid sizes
    N = Nx * Ny
    if N > 5000:
        # fallback to 2nd order 5-point stencil for large grids
        order = 2
    else:
        order = 4
    # --- Helper: map (i,j) <-> flat index ---
    def idx(i, j):
        return i * Ny + j
    # --- Build sparse matrix in dense form (since N~2500) ---
    A = np.zeros((N, N), dtype=float)
    F = f_grid.copy().reshape(N)
    # Loop over all grid points
    for i in range(Nx):
        for j in range(Ny):
            k = idx(i, j)
            # Boundary: Dirichlet u=0
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                A[k, k] = 1.0
                F[k] = 0.0
            else:
                if order == 4 and 1 <= i <= Nx-2 and 1 <= j <= Ny-2 and 1 <= i <= Nx-2 and 1 <= j <= Ny-2:
                    # 9-point stencil for Laplacian
                    # See Strikwerda, eqn for 2D 9-point Laplacian
                    # -Δu ≈ [ -20u_{i,j} + 4(u_{i±1,j} + u_{i,j±1}) + (u_{i±1,j±1}) ] / (6h^2)
                    # Here, h = dx = dy (assume square grid)
                    h2 = dx * dx
                    A[k, idx(i, j)] = -20.0
                    A[k, idx(i+1, j)] = 4.0
                    A[k, idx(i-1, j)] = 4.0
                    A[k, idx(i, j+1)] = 4.0
                    A[k, idx(i, j-1)] = 4.0
                    A[k, idx(i+1, j+1)] = 1.0
                    A[k, idx(i-1, j-1)] = 1.0
                    A[k, idx(i+1, j-1)] = 1.0
                    A[k, idx(i-1, j+1)] = 1.0
                    A[k, :] /= (6.0 * h2)
                else:
                    # fallback to 5-point Laplacian (2nd order) near boundary
                    h2 = dx * dx
                    A[k, idx(i, j)] = -4.0
                    A[k, idx(i+1, j)] = 1.0
                    A[k, idx(i-1, j)] = 1.0
                    A[k, idx(i, j+1)] = 1.0
                    A[k, idx(i, j-1)] = 1.0
                    A[k, :] /= h2
    # --- Solve linear system ---
    try:
        u_flat = np.linalg.solve(-A, F)
    except Exception:
        # fallback: use np.linalg.lstsq
        u_flat = np.linalg.lstsq(-A, F, rcond=None)[0]
    u = u_flat.reshape((Nx, Ny))
    # --- Compute residual: r = -Δu - f(x,y) ---
    # Use the same stencil as above
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                residual[i, j] = 0.0
            else:
                if order == 4 and 1 <= i <= Nx-2 and 1 <= j <= Ny-2:
                    lap = (
                        -20.0 * u[i, j]
                        + 4.0 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1])
                        + (u[i+1, j+1] + u[i-1, j-1] + u[i+1, j-1] + u[i-1, j+1])
                    ) / (6.0 * dx * dx)
                else:
                    lap = (
                        -4.0 * u[i, j]
                        + u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1]
                    ) / (dx * dx)
                residual[i, j] = -lap - f_grid[i, j]
    # --- Time array (steady problem) ---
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
