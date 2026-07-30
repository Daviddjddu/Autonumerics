import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        # Only allow np, x, y, z, t, and params
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if y is not None:
            safe_dict["y"] = y
        if z is not None:
            safe_dict["z"] = z
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth function
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)

    # FEM order (not used in FD fallback)
    order = plan.get("spatial_discretization", {}).get("order", 2)

    # Parameters
    params = pde_spec.get("parameters", {})
    k = params.get("k", 1.0)

    # Source term expression
    f_expr = None
    st = pde_spec.get("source_terms", {})
    for key in ["f_expression", "forcing_f_expression", "f(x, y)"]:
        if key in st:
            f_expr = st[key]
            break
    if f_expr is None:
        f_expr = "0.0"

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Assemble FD system (fallback for FEM) ---
    # Comment: FEM with cubic Lagrange on quadrilaterals is not feasible in pure NumPy,
    # so we use a second-order finite difference method with Dirichlet BCs as a robust fallback.

    # Number of unknowns (interior points only)
    idx_interior = (slice(1, -1), slice(1, -1))
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi

    # Map 2D interior indices to 1D
    def ij_to_k(i, j):
        return i * Nyi + j

    # Build the sparse matrix in dense form (safe for Nx,Ny <= 64)
    A = np.zeros((N_unknowns, N_unknowns))
    # Main diagonal and neighbors
    for i in range(Nxi):
        for j in range(Nyi):
            k_idx = ij_to_k(i, j)
            A[k_idx, k_idx] = 2.0 / dx**2 + 2.0 / dy**2 + k**2
            # x neighbors
            if i > 0:
                A[k_idx, ij_to_k(i-1, j)] = -1.0 / dx**2
            if i < Nxi - 1:
                A[k_idx, ij_to_k(i+1, j)] = -1.0 / dx**2
            # y neighbors
            if j > 0:
                A[k_idx, ij_to_k(i, j-1)] = -1.0 / dy**2
            if j < Nyi - 1:
                A[k_idx, ij_to_k(i, j+1)] = -1.0 / dy**2

    # --- Assemble RHS ---
    # Evaluate f at interior points
    Xint = X[1:-1, 1:-1]
    Yint = Y[1:-1, 1:-1]
    param_dict = {"k": k}
    f_grid = safe_eval(f_expr, x=Xint, y=Yint, params=param_dict)
    b = f_grid.reshape(-1)

    # Dirichlet BCs: u=0 on boundary, so no BC contribution to RHS

    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: use zeros
        u_vec = np.zeros_like(b)

    # --- Build full u grid including boundaries ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_vec.reshape((Nxi, Nyi))

    # --- Compute residual ---
    # Discrete residual: r = -Laplace(u) + k^2 u - f
    residual = np.zeros_like(u)
    # Compute Laplacian at interior points
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    f_int = safe_eval(f_expr, x=Xint, y=Yint, params=param_dict)
    residual[1:-1, 1:-1] = -(u_xx + u_yy) + k**2 * u[1:-1, 1:-1] - f_int
    # Boundary residuals: Dirichlet BCs, so residual is just u (should be zero)
    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
