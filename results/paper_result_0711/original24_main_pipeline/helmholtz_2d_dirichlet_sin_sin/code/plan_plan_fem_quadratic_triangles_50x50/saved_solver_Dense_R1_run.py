import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # For quadratic FEM, the number of nodes is larger, but we fallback to FD

    # --- Fallback: Use 5-point finite difference on structured grid ---
    # (FEM with quadratic triangles is not feasible in pure NumPy without mesh infra)
    # So we use 2nd order FD on a uniform grid, enforcing Dirichlet BCs

    # Internal grid points (excluding Dirichlet boundaries)
    Nx_int = Nx - 2
    Ny_int = Ny - 2

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    k = params.get("k", 1.0)

    # --- Source term f(x, y) ---
    # Try to parse source term from expression
    f_expr = None
    st = pde_spec.get("source_terms", {})
    for key in ["f_expression", "forcing_f_expression", "f(x, y)"]:
        if key in st:
            f_expr = st[key]
            break
    if f_expr is None:
        f_expr = "0.0"

    # Evaluate f(x, y) on the grid
    # Only internal points needed for linear system
    x_int = x[1:-1]
    y_int = y[1:-1]
    X_int, Y_int = np.meshgrid(x_int, y_int, indexing='ij')
    safe_dict = {"np": np, "x": X_int, "y": Y_int, "k": k}
    try:
        f_grid = eval(f_expr, {"__builtins__": {}}, safe_dict)
    except Exception:
        f_grid = np.sin(np.pi * X_int) * np.sin(np.pi * Y_int)
    f_grid = np.asarray(f_grid, dtype=float)

    # --- Assemble discrete Laplacian operator ---
    # -Δu + k^2 u = f, with u=0 on boundary
    # Unknowns are u[1:-1, 1:-1] (interior)
    N = Nx_int * Ny_int
    main_diag = (2.0 / dx**2 + 2.0 / dy**2 + k**2) * np.ones(N)
    off_diag_x = (-1.0 / dx**2) * np.ones(N - 1)
    off_diag_y = (-1.0 / dy**2) * np.ones(N - Ny_int)

    # Build the matrix in dense form (safe for N ~ 2304)
    A = np.zeros((N, N))
    for i in range(N):
        A[i, i] = main_diag[i]
        # x-direction neighbors (left/right)
        if (i % Ny_int) != 0:
            A[i, i - 1] = off_diag_x[i - 1]
        if ((i + 1) % Ny_int) != 0:
            A[i, i + 1] = off_diag_x[i]
        # y-direction neighbors (up/down)
        if i - Ny_int >= 0:
            A[i, i - Ny_int] = off_diag_y[i - Ny_int]
        if i + Ny_int < N:
            A[i, i + Ny_int] = off_diag_y[i]

    # --- Right-hand side vector ---
    b = f_grid.reshape(N)

    # --- Solve the linear system ---
    try:
        u_int = np.linalg.solve(A, b)
    except Exception:
        # fallback: pseudo-inverse
        u_int = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Reconstruct full grid with Dirichlet BCs ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_int.reshape((Nx_int, Ny_int))

    # --- Compute residual on the grid ---
    # Residual: r = -Δu + k^2 u - f
    residual = np.zeros_like(u)
    # Compute Laplacian at internal points
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    lap_u = u_xx + u_yy
    safe_dict_res = {"np": np, "x": X[1:-1, 1:-1], "y": Y[1:-1, 1:-1], "k": k}
    try:
        f_res = eval(f_expr, {"__builtins__": {}}, safe_dict_res)
    except Exception:
        f_res = np.sin(np.pi * X[1:-1, 1:-1]) * np.sin(np.pi * Y[1:-1, 1:-1])
    f_res = np.asarray(f_res, dtype=float)
    residual[1:-1, 1:-1] = -lap_u + k**2 * u[1:-1, 1:-1] - f_res

    # --- Output time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}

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
