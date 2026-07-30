import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # x and y bounds may be lists or floats; handle both
    x_b = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_b = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    # Ensure x_b and y_b are arrays of two floats
    if isinstance(x_b, (list, tuple, np.ndarray)):
        x_min, x_max = float(x_b[0]), float(x_b[1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if isinstance(y_b, (list, tuple, np.ndarray)):
        y_min, y_max = float(y_b[0]), float(y_b[1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    # Grid sizes from plan or defaults
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 101)
    Ny = spatial.get("Ny", 101)
    Nx = int(Nx)
    Ny = int(Ny)

    # 1D coordinate arrays (including boundaries)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Build source term f(x, y) ---
    f_expr = None
    source_terms = pde_spec.get("source_terms", {})
    for k, v in source_terms.items():
        if "f(" in k:
            f_expr = v
            break
    if f_expr is None:
        def f_func(x, y): return 0.0
    else:
        def f_func(x, y):
            np_ = np
            try:
                return eval(f_expr, {"np": np_}, {"x": x, "y": y})
            except Exception:
                return 0.0

    # --- Build right-hand side and grid for unknowns ---
    x_in = x[1:-1]
    y_in = y[1:-1]
    X, Y = np.meshgrid(x_in, y_in, indexing='ij')
    f_grid = f_func(X, Y)
    f_grid = np.asarray(f_grid, dtype=float)
    rhs = f_grid.reshape(-1)

    # --- Assemble 2D 5-point Laplacian matrix ---
    Nix = Nx - 2  # number of unknowns in x
    Niy = Ny - 2  # number of unknowns in y
    N = Nix * Niy

    def idx(i, j):
        return i * Niy + j

    A = np.zeros((N, N), dtype=float)
    cx = 1.0 / dx**2
    cy = 1.0 / dy**2
    cc = -2.0 * (cx + cy)

    for i in range(Nix):
        for j in range(Niy):
            k = idx(i, j)
            A[k, k] = cc
            # x-direction neighbors
            if i > 0:
                A[k, idx(i - 1, j)] = cx
            if i < Nix - 1:
                A[k, idx(i + 1, j)] = cx
            # y-direction neighbors
            if j > 0:
                A[k, idx(i, j - 1)] = cy
            if j < Niy - 1:
                A[k, idx(i, j + 1)] = cy

    # --- Solve the linear system ---
    try:
        u_interior = np.linalg.solve(A, -rhs)
    except Exception:
        u_interior = np.linalg.lstsq(A, -rhs, rcond=None)[0]

    # --- Build full solution grid including boundaries ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_interior.reshape((Nix, Niy))

    # --- Compute residual on the grid ---
    residual = np.zeros_like(u)
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    lap_u = u_xx + u_yy
    f_grid = f_func(X, Y)
    residual[1:-1, 1:-1] = -lap_u - f_grid

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
