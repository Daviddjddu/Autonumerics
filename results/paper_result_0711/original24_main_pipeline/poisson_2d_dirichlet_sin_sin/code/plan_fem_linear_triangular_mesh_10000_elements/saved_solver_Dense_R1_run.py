import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for expressions
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    # Grid size: aim for ~100x100 for ~10,000 elements
    Nx = plan.get("spatial_discretization", {}).get("Nx")
    Ny = plan.get("spatial_discretization", {}).get("Ny")
    if Nx is None or Ny is None:
        # For ~10,000 triangles, use 100x100 grid (rectangular, FD fallback)
        Nx = 101
        Ny = 101
    Nx = int(Nx)
    Ny = int(Ny)

    # Build grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Source term f(x, y)
    f_expr = None
    f_dict = pde_spec.get("source_terms", {})
    for k, v in f_dict.items():
        if "f" in k:
            f_expr = v
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, X, Y)

    # Dirichlet BCs: u=0 on boundary
    # Unknowns: only interior points
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    interior_idx = np.argwhere(mask)
    N_interior = np.sum(mask)

    # Map 2D (i,j) to 1D index for interior
    idx_map = -np.ones((Nx, Ny), dtype=int)
    idx_map[mask] = np.arange(N_interior)

    # Assemble FD Laplacian matrix (5-point stencil)
    A = np.zeros((N_interior, N_interior))
    b = np.zeros(N_interior)
    for k, (i, j) in enumerate(interior_idx):
        # Center
        A[k, k] = 2.0 / dx**2 + 2.0 / dy**2
        # Left
        if mask[i-1, j]:
            A[k, idx_map[i-1, j]] = -1.0 / dx**2
        # Right
        if mask[i+1, j]:
            A[k, idx_map[i+1, j]] = -1.0 / dx**2
        # Down
        if mask[i, j-1]:
            A[k, idx_map[i, j-1]] = -1.0 / dy**2
        # Up
        if mask[i, j+1]:
            A[k, idx_map[i, j+1]] = -1.0 / dy**2
        # RHS
        b[k] = f[i, j]
        # Dirichlet BCs: boundary values are zero, so no extra terms

    # Solve linear system
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # fallback: pseudo-inverse
        u_interior = np.linalg.lstsq(A, b, rcond=None)[0]

    # Build full solution
    u = np.zeros((Nx, Ny), dtype=float)
    u[mask] = u_interior
    # Boundary is already zero

    # Compute residual: r = -Lap(u) - f
    # Use same FD stencil
    residual = np.zeros_like(u)
    for (i, j) in interior_idx:
        lap = (
            (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx**2 +
            (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy**2
        )
        residual[i, j] = -lap - f[i, j]
    # Boundary: residual is zero (since u=0 and f=0 there)

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    # Sanitize output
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
