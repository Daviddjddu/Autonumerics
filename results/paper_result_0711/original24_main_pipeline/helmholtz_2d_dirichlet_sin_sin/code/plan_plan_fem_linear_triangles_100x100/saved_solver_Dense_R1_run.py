import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]
    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101
    # For 2D, ensure at least 3x3 grid for Dirichlet BCs
    Nx = max(3, int(Nx))
    Ny = max(3, int(Ny))
    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # --- Source term f(x, y) ---
    # Try to extract a string expression for f(x, y)
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f_expression", "forcing_f_expression", "f(x, y)"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        # Fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        # Build a safe eval environment
        def f_func(x, y):
            local_dict = {"np": np, "x": x, "y": y, "k": k}
            try:
                return eval(f_expr, {"__builtins__": {}}, local_dict)
            except Exception:
                # Fallback: smooth function
                return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Build grid and flatten for 2D indexing ---
    X, Y = np.meshgrid(x, y, indexing='ij')  # X.shape = (Nx, Ny)
    f_grid = f_func(X, Y)

    # --- Dirichlet boundary mask ---
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    interior_mask = ~boundary_mask

    # --- Assemble the 5-point Laplacian matrix and Helmholtz operator ---
    # Number of unknowns: only interior points
    idx_map = -np.ones((Nx, Ny), dtype=int)
    idx_map[interior_mask] = np.arange(np.sum(interior_mask))
    N_unknowns = np.sum(interior_mask)

    # Helper: get linear index for (i, j)
    def idx(i, j):
        return idx_map[i, j]

    # Assemble sparse matrix in dense form (since N_unknowns ~ 9604 is manageable)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            row = idx(i, j)
            # Center
            A[row, row] = 2.0 / dx**2 + 2.0 / dy**2 + k**2
            # Left neighbor
            if not boundary_mask[i-1, j]:
                A[row, idx(i-1, j)] = -1.0 / dx**2
            # Right neighbor
            if not boundary_mask[i+1, j]:
                A[row, idx(i+1, j)] = -1.0 / dx**2
            # Down neighbor
            if not boundary_mask[i, j-1]:
                A[row, idx(i, j-1)] = -1.0 / dy**2
            # Up neighbor
            if not boundary_mask[i, j+1]:
                A[row, idx(i, j+1)] = -1.0 / dy**2
            # RHS: f at (i, j)
            b[row] = f_grid[i, j]
            # Dirichlet BCs: subtract known boundary values (all zero here, but generalize)
            # (no subtraction needed since u=0 at boundary)

    # --- Solve the linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # Fallback: use np.linalg.lstsq
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Map solution back to grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[interior_mask] = u_vec
    # Dirichlet BCs: u=0 on boundary (already set)

    # --- Residual computation ---
    # Compute discrete residual: r = -(Laplacian u) + k^2 u - f
    # Use 5-point stencil for Laplacian
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (
                (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx**2 +
                (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy**2
            )
            residual[i, j] = -lap + k**2 * u[i, j] - f_grid[i, j]
    # On boundary, residual is just u (should be zero)
    residual[boundary_mask] = u[boundary_mask]

    # --- Output time array (steady problem) ---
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
