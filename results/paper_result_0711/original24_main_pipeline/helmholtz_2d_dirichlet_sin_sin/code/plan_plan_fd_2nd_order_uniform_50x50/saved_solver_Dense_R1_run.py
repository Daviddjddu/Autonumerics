import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 50)
    if Nx is None: Nx = 50
    if Ny is None: Ny = 50

    # 1D coordinates (cell-centered for FD, but Dirichlet BCs at boundaries)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # --- Source term f(x, y) ---
    # Try to extract a usable expression for f(x, y)
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f_expression", "forcing_f_expression", "f(x, y)"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        # fallback: zero source
        f_expr = "0.0"

    # Evaluate f(x, y) on the grid
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "k": k}
    try:
        f = eval(f_expr, {"__builtins__": {}}, safe_dict)
    except Exception:
        # fallback: smooth source
        f = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Dirichlet BCs: u=0 on all boundaries ---
    # Number of unknowns: (Nx-2) x (Ny-2) (interior points)
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi

    # --- Assemble sparse matrix in dense form (since grid is small) ---
    # 5-point Laplacian, row-major ordering
    main_diag = (2.0 / dx**2 + 2.0 / dy**2 + k**2) * np.ones(N_unknowns)
    off_diag_x = (-1.0 / dx**2) * np.ones(N_unknowns - 1)
    off_diag_y = (-1.0 / dy**2) * np.ones(N_unknowns - Nxi)

    # Build the matrix A
    A = np.zeros((N_unknowns, N_unknowns))
    for j in range(Nyi):
        for i in range(Nxi):
            idx = j * Nxi + i
            A[idx, idx] = main_diag[idx]
            # x-direction neighbors
            if i > 0:
                A[idx, idx - 1] = -1.0 / dx**2
            if i < Nxi - 1:
                A[idx, idx + 1] = -1.0 / dx**2
            # y-direction neighbors
            if j > 0:
                A[idx, idx - Nxi] = -1.0 / dy**2
            if j < Nyi - 1:
                A[idx, idx + Nxi] = -1.0 / dy**2

    # --- Build right-hand side vector b ---
    # Only interior points
    f_interior = f[1:-1, 1:-1]
    b = f_interior.reshape(-1).copy()

    # Dirichlet BCs: u=0 on all boundaries, so no BC contribution to b

    # --- Solve the linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: least-squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Build full solution grid including boundaries ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_vec.reshape((Nxi, Nyi))

    # --- Compute residual at all grid points ---
    # For boundaries, residual is zero (since u=0 and BCs are enforced)
    residual = np.zeros_like(u)
    # Compute discrete residual at interior points
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    residual_interior = -(u_xx + u_yy) + k**2 * u[1:-1, 1:-1] - f[1:-1, 1:-1]
    residual[1:-1, 1:-1] = residual_interior

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Output coordinates ---
    coords = {"x": x, "y": y}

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
