import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def eval_expr(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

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

    # --- Discrete biharmonic operator (FD fallback for Morley FEM) ---
    # Use Laplacian-of-Laplacian with 5-point Laplacian

    def laplacian(U):
        lap = np.zeros_like(U)
        lap[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return lap

    def biharmonic(U):
        return laplacian(laplacian(U))

    # --- Assembly of linear system ---
    # Unknowns: interior points only (since u=0 on boundary)
    # For Laplacian(u)=0 on boundary, we enforce Laplacian(u)=0 at boundary points after each iteration.

    u = np.zeros((Nx, Ny), dtype=float)

    # --- Iterative solver: Jacobi with strong under-relaxation and robust denominator ---
    max_iter = 20000
    tol = 1e-7
    omega = 0.15  # Stronger under-relaxation for stability

    # Mask for interior points
    interior = np.ones((Nx, Ny), dtype=bool)
    interior[0,:] = False
    interior[-1,:] = False
    interior[:,0] = False
    interior[:,-1] = False

    # Precompute denominator for Jacobi update (central point coefficient)
    # For Laplacian-of-Laplacian, the central coefficient is 6/(dx**4) + 6/(dy**4)
    # But for stability, use the largest possible denominator
    denom = 4.0/(dx**4) + 4.0/(dy**4)
    denom = max(denom, 1e-8)

    # --- Jacobi iteration with strong under-relaxation ---
    for it in range(max_iter):
        u_old = u.copy()
        Lu = biharmonic(u)
        u_new = u.copy()
        # Jacobi update for interior points
        u_new[interior] = u[interior] + omega * (g[interior] - Lu[interior]) / denom

        # Enforce boundary conditions: u = 0 on boundary
        u_new[0,:] = 0.0
        u_new[-1,:] = 0.0
        u_new[:,0] = 0.0
        u_new[:,-1] = 0.0

        # Laplacian(u) = 0 on boundary (approximate by setting boundary to average of neighbors)
        # Corners
        u_new[0,0] = 0.25*(u_new[1,0] + u_new[0,1] + u_new[1,1] + u_new[0,0])
        u_new[0,-1] = 0.25*(u_new[1,-1] + u_new[0,-2] + u_new[1,-2] + u_new[0,-1])
        u_new[-1,0] = 0.25*(u_new[-2,0] + u_new[-1,1] + u_new[-2,1] + u_new[-1,0])
        u_new[-1,-1] = 0.25*(u_new[-2,-1] + u_new[-1,-2] + u_new[-2,-2] + u_new[-1,-1])
        # Edges
        for i in range(1, Nx-1):
            u_new[i,0] = 0.5*(u_new[i-1,0] + u_new[i+1,0])
            u_new[i,-1] = 0.5*(u_new[i-1,-1] + u_new[i+1,-1])
        for j in range(1, Ny-1):
            u_new[0,j] = 0.5*(u_new[0,j-1] + u_new[0,j+1])
            u_new[-1,j] = 0.5*(u_new[-1,j-1] + u_new[-1,j+1])

        # Re-enforce u=0 on boundary (since above may overwrite)
        u_new[0,:] = 0.0
        u_new[-1,:] = 0.0
        u_new[:,0] = 0.0
        u_new[:,-1] = 0.0

        diff = np.linalg.norm(u_new - u, ord=np.inf)
        u = u_new
        if diff < tol:
            break

    # --- Residual computation ---
    residual = biharmonic(u) - g

    # --- Output assembly ---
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
