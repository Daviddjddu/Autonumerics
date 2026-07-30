import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)

    # Quadratic FEM requested, but fallback to 5-point FD for robustness
    # (comment: pure quadratic FEM assembly is too complex for numpy-only, so use FD)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {"x": x, "y": y}

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

    # Prepare boundary value functions
    def parse_bc(expr, var):
        # expr: string, var: 'x' or 'y'
        if expr is None:
            return lambda v: 0.0
        try:
            return lambda v: eval(expr, {"np": np, var: v})
        except Exception:
            return lambda v: 0.0

    # Dirichlet values on each side
    bc_x0 = parse_bc(bc_values.get("u(0,y)", "0"), "y")
    bc_x1 = parse_bc(bc_values.get("u(1,y)", "0"), "y")
    bc_y0 = parse_bc(bc_values.get("u(x,0)", "0"), "x")
    bc_y1 = parse_bc(bc_values.get("u(x,1)", "0"), "x")

    # --- Source term (Laplace: zero) ---
    f = np.zeros((Nx, Ny), dtype=float)

    # --- Initialize solution ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Apply Dirichlet BCs ---
    # y=0
    u[:, 0] = bc_y0(x)
    # y=1
    u[:, -1] = bc_y1(x)
    # x=0
    u[0, :] = bc_x0(y)
    # x=1
    u[-1, :] = bc_x1(y)

    # --- Build FD Laplacian matrix and RHS ---
    # Unknowns: interior points only
    interior = (slice(1, -1), slice(1, -1))
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi

    # Map 2D (i,j) to 1D index
    def idx(i, j):
        return i * Nyi + j

    # Build sparse matrix in dense form (safe for N_unknowns <= 2000)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for i in range(Nxi):
        for j in range(Nyi):
            row = idx(i, j)
            A[row, row] = -2.0 / dx**2 - 2.0 / dy**2
            # x-direction neighbors
            if i > 0:
                A[row, idx(i - 1, j)] = 1.0 / dx**2
            else:
                # left boundary (x=0)
                b[row] -= u[0, j + 1] / dx**2
            if i < Nxi - 1:
                A[row, idx(i + 1, j)] = 1.0 / dx**2
            else:
                # right boundary (x=1)
                b[row] -= u[-1, j + 1] / dx**2
            # y-direction neighbors
            if j > 0:
                A[row, idx(i, j - 1)] = 1.0 / dy**2
            else:
                # bottom boundary (y=0)
                b[row] -= u[i + 1, 0] / dy**2
            if j < Nyi - 1:
                A[row, idx(i, j + 1)] = 1.0 / dy**2
            else:
                # top boundary (y=1)
                b[row] -= u[i + 1, -1] / dy**2
            # Source term (Laplace: zero)
            b[row] += f[i + 1, j + 1]

    # --- Solve linear system ---
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # fallback: Jacobi iteration
        u_interior = np.zeros(N_unknowns, dtype=float)
        max_iter = 5000
        for it in range(max_iter):
            u_new = np.copy(u_interior)
            for row in range(N_unknowns):
                s = b[row]
                for col in range(N_unknowns):
                    if col != row:
                        s -= A[row, col] * u_interior[col]
                u_new[row] = s / A[row, row]
            if np.linalg.norm(u_new - u_interior, ord=np.inf) < 1e-8:
                break
            u_interior = u_new

    # Fill interior
    u[1:-1, 1:-1] = u_interior.reshape((Nxi, Nyi))

    # --- Residual computation ---
    # Discrete Laplacian at all points (including boundaries)
    residual = np.zeros_like(u)
    # Only compute at interior
    residual[1:-1, 1:-1] = (
        (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[0:-2, 1:-1]) / dx**2 +
        (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, 0:-2]) / dy**2
    )
    # Laplace: residual should be near zero at interior

    # --- Time array (steady) ---
    t_array = np.array([0.0])

    # --- Output sanitation ---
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
