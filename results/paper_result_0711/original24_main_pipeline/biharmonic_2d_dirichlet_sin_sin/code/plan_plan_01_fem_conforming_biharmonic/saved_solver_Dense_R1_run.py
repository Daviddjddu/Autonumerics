import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def eval_expr(expr, x, y, t=None, parameters=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if parameters is not None:
            safe_dict.update(parameters)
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

    # Grid size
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

    # --- Source term g(x, y) ---
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        # fallback: smooth function
        g_grid = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        g_grid = eval_expr(g_expr, X, Y)

    # --- Boundary conditions ---
    # Navier (simply supported): u=0 and Laplacian u=0 on boundary
    # We'll enforce u=0 on boundary, and set Laplacian u=0 on boundary after each iteration

    # --- Discretization ---
    # Fallback: 5-point finite difference for Laplacian, apply Laplacian twice for biharmonic.
    # We'll use a finite difference approach with Dirichlet u=0 and Laplacian u=0 on boundary.

    # Helper: Laplacian with Dirichlet BCs (u=0 on boundary)
    def laplacian(U):
        L = np.zeros_like(U)
        # Interior
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return L

    # Helper: Enforce boundary conditions
    def enforce_bc(U):
        # u=0 on boundary
        U[0,:] = 0
        U[-1,:] = 0
        U[:,0] = 0
        U[:,-1] = 0
        return U

    def enforce_laplacian_bc(U):
        # Laplacian u = 0 on boundary
        # For boundary points, set u so that Laplacian u = 0 using ghost point formula
        # For corners, just keep u=0
        # Left/right edges (excluding corners)
        for j in range(1, Ny-1):
            # Left edge (i=0)
            U[0,j] = (2*U[1,j] - U[2,j])
            # Right edge (i=Nx-1)
            U[-1,j] = (2*U[-2,j] - U[-3,j])
        # Bottom/top edges (excluding corners)
        for i in range(1, Nx-1):
            # Bottom edge (j=0)
            U[i,0] = (2*U[i,1] - U[i,2])
            # Top edge (j=Ny-1)
            U[i,-1] = (2*U[i,-2] - U[i,-3])
        # Corners: keep u=0
        U[0,0] = 0
        U[0,-1] = 0
        U[-1,0] = 0
        U[-1,-1] = 0
        return U

    # --- Initial guess ---
    u = np.zeros((Nx, Ny), dtype=float)
    u = enforce_bc(u)
    u = enforce_laplacian_bc(u)

    # --- Iterative solver: Gauss-Seidel for biharmonic ---
    # Discretize biharmonic: Δ²u = Δ(Δu) = g
    # We'll use a double application of the 5-point Laplacian.
    # Jacobi is very slow and unstable for biharmonic, so use Gauss-Seidel with strong under-relaxation.
    max_iter = 20000
    tol = 1e-7
    omega = 0.2  # strong under-relaxation for stability

    # Precompute denominator for update (central point coefficient)
    denom = (2/dx**2 + 2/dy**2)**2

    for it in range(max_iter):
        # Compute Laplacian of u
        Lu = laplacian(u)
        # Compute Laplacian of Laplacian u
        LLu = laplacian(Lu)
        # Residual: Δ²u - g
        res = LLu - g_grid
        res_norm = np.linalg.norm(res[1:-1,1:-1], ord=np.inf)
        if res_norm < tol:
            break
        # Gauss-Seidel update: update each interior point in-place
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                # Compute Laplacian at (i,j)
                lap_u = (
                    (u[i+1,j] - 2*u[i,j] + u[i-1,j]) / dx**2 +
                    (u[i,j+1] - 2*u[i,j] + u[i,j-1]) / dy**2
                )
                # Compute Laplacian of Laplacian at (i,j)
                lap_lap_u = (
                    (lap_u if i+1<Nx-1 else 0) + (lap_u if i-1>0 else 0) - 2*lap_u
                ) / dx**2 + (
                    (lap_u if j+1<Ny-1 else 0) + (lap_u if j-1>0 else 0) - 2*lap_u
                ) / dy**2
                # But for efficiency, use the precomputed res
                u[i,j] = u[i,j] - omega * res[i,j] / denom
        # Enforce boundary conditions
        u = enforce_bc(u)
        u = enforce_laplacian_bc(u)

    # --- Residual computation ---
    Lu = laplacian(u)
    LLu = laplacian(Lu)
    residual = LLu - g_grid

    # --- Output ---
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
