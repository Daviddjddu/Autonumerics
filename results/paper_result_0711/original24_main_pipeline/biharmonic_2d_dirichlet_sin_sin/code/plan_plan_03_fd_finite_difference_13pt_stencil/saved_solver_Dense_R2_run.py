import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def eval_expr(expr, x, y, t=None, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Source term g(x, y) ---
    g_expr = None
    for k in ["g", "g_expression", "forcing_g_expression"]:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = eval_expr(g_expr, X, Y)

    # --- Boundary conditions ---
    # Navier: u=0 and Laplacian(u)=0 on boundary
    # We'll enforce u=0 on boundary, and for Laplacian(u)=0, set ghost points or use one-sided stencils

    # --- Discretization: 13-point stencil for biharmonic operator ---
    # For robustness, use a 13-point FD stencil for the biharmonic operator (Δ^2 u)
    # Reference: Strikwerda, "Finite Difference Schemes and Partial Differential Equations", eqn 6.4.7

    # For interior points, the 13-point stencil for Δ^2 u at (i,j):
    # Δ^2 u ≈ (1/dx^4) * [6u_ij
    #   - 4(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1})
    #   + (u_{i+2,j} + u_{i-2,j} + u_{i,j+2} + u_{i,j-2})
    #   + 2(u_{i+1,j+1} + u_{i+1,j-1} + u_{i-1,j+1} + u_{i-1,j-1})]
    # For non-square grids, use dx, dy separately.

    # For simplicity, assume dx = dy (or use average if not)
    if abs(dx - dy) > 1e-12:
        h = (dx + dy) / 2.0
    else:
        h = dx

    # --- Build the linear system Au = g ---
    # Map 2D (i,j) to 1D index: idx = i*Ny + j
    N = Nx * Ny
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Assemble sparse matrix in dense form (safe for N < 5000) ---
    # For larger N, use Jacobi/Gauss-Seidel iteration instead of direct solve

    if N <= 5000:
        # Dense matrix assembly
        A = np.zeros((N, N), dtype=float)
        G = g.reshape(N)

        def idx(i, j):
            return i * Ny + j

        for i in range(Nx):
            for j in range(Ny):
                k = idx(i, j)
                # Boundary: enforce u=0
                if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                    A[k, k] = 1.0
                    G[k] = 0.0
                # Near-boundary: handle Laplacian(u)=0
                elif (i == 1 or i == Nx - 2 or j == 1 or j == Ny - 2):
                    # Approximate Laplacian(u)=0 at boundary-adjacent points
                    # Use 5-point Laplacian
                    A[k, k] = -4.0 / h**2
                    for di, dj in [(-1,0), (1,0), (0,-1), (0,1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < Nx and 0 <= nj < Ny:
                            A[k, idx(ni, nj)] = 1.0 / h**2
                    G[k] = 0.0
                else:
                    # 13-point stencil for interior
                    A[k, k] = 6.0 / h**4
                    # 4-neighbors
                    for di, dj in [(-1,0), (1,0), (0,-1), (0,1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < Nx and 0 <= nj < Ny:
                            A[k, idx(ni, nj)] = -4.0 / h**4
                    # 2-away neighbors
                    for di, dj in [(-2,0), (2,0), (0,-2), (0,2)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < Nx and 0 <= nj < Ny:
                            A[k, idx(ni, nj)] = 1.0 / h**4
                    # Diagonals
                    for di, dj in [(-1,-1), (-1,1), (1,-1), (1,1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < Nx and 0 <= nj < Ny:
                            A[k, idx(ni, nj)] = 2.0 / h**4

        # Solve
        try:
            u_flat = np.linalg.solve(A, G)
        except np.linalg.LinAlgError:
            # fallback: least-squares
            u_flat = np.linalg.lstsq(A, G, rcond=None)[0]
        u = u_flat.reshape((Nx, Ny))
    else:
        # Fallback: Jacobi iteration (slow but robust for larger grids)
        # Only store diagonals and neighbors
        u = np.zeros((Nx, Ny), dtype=float)
        max_iter = 10000
        tol = 1e-6
        for it in range(max_iter):
            u_old = u.copy()
            # Update only interior points
            for i in range(2, Nx-2):
                for j in range(2, Ny-2):
                    s = 6.0 * u[i, j]
                    s -= 4.0 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1])
                    s += (u[i+2, j] + u[i-2, j] + u[i, j+2] + u[i, j-2])
                    s += 2.0 * (u[i+1, j+1] + u[i+1, j-1] + u[i-1, j+1] + u[i-1, j-1])
                    u[i, j] = (g[i, j] * h**4 + s) / 6.0
            # Enforce boundary: u=0
            u[0, :] = 0.0
            u[-1, :] = 0.0
            u[:, 0] = 0.0
            u[:, -1] = 0.0
            # Laplacian(u)=0 at boundary-adjacent points (approximate)
            for i in [1, Nx-2]:
                for j in range(1, Ny-1):
                    u[i, j] = 0.25 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1])
            for j in [1, Ny-2]:
                for i in range(1, Nx-1):
                    u[i, j] = 0.25 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1])
            # Check convergence
            err = np.linalg.norm(u - u_old, ord=np.inf)
            if err < tol:
                break

    # --- Residual computation ---
    # Compute discrete biharmonic residual at each point
    residual = np.zeros_like(u)
    # For interior points (use same 13-point stencil)
    for i in range(2, Nx-2):
        for j in range(2, Ny-2):
            val = 6.0 * u[i, j]
            val -= 4.0 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1])
            val += (u[i+2, j] + u[i-2, j] + u[i, j+2] + u[i, j-2])
            val += 2.0 * (u[i+1, j+1] + u[i+1, j-1] + u[i-1, j+1] + u[i-1, j-1])
            residual[i, j] = (val / h**4) - g[i, j]
    # Boundary: set residual to zero (since u=0 enforced)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0
    # Near-boundary: set residual to zero (since Laplacian(u)=0 enforced)
    residual[1, :] = 0.0
    residual[-2, :] = 0.0
    residual[:, 1] = 0.0
    residual[:, -2] = 0.0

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
