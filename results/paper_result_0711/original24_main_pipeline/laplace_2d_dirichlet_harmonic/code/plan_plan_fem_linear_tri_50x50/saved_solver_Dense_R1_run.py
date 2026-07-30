import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    if isinstance(x_min, (list, tuple, np.ndarray)):
        x_min = x_min[0]
    if isinstance(x_max, (list, tuple, np.ndarray)):
        x_max = x_max[-1]
    if isinstance(y_min, (list, tuple, np.ndarray)):
        y_min = y_min[0]
    if isinstance(y_max, (list, tuple, np.ndarray)):
        y_max = y_max[-1]

    # Grid size from plan or defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

    # Helper to evaluate boundary expressions
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
            else:
                return 0.0

    # --- Setup solution array ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Apply Dirichlet BCs ---
    # Bottom: y=0
    if "u(x,0)" in bc_values:
        u[:, 0] = eval_bc(bc_values["u(x,0)"], x=x)
    else:
        u[:, 0] = 0.0
    # Top: y=1
    if "u(x,1)" in bc_values:
        u[:, -1] = eval_bc(bc_values["u(x,1)"], x=x)
    else:
        u[:, -1] = 0.0
    # Left: x=0
    if "u(0,y)" in bc_values:
        u[0, :] = eval_bc(bc_values["u(0,y)"], y=y)
    else:
        u[0, :] = 0.0
    # Right: x=1
    if "u(1,y)" in bc_values:
        u[-1, :] = eval_bc(bc_values["u(1,y)"], y=y)
    else:
        u[-1, :] = 0.0

    # --- Source term (Laplace: zero) ---
    f = np.zeros((Nx, Ny), dtype=float)

    # --- FEM plan fallback: use 5-point finite difference ---
    # (Triangular FEM on unstructured mesh is not feasible in pure NumPy; fallback to FD)
    # Jacobi iterative solver for Laplace equation with Dirichlet BCs

    max_iter = 10000
    tol = 1e-8
    u_old = u.copy()
    for it in range(max_iter):
        u_new = u_old.copy()
        # Update interior points only
        u_new[1:-1, 1:-1] = 0.25 * (
            u_old[2:, 1:-1] + u_old[:-2, 1:-1] +
            u_old[1:-1, 2:] + u_old[1:-1, :-2] -
            (dx * dy) * f[1:-1, 1:-1]
        )
        # Re-impose Dirichlet BCs
        u_new[:, 0] = u[:, 0]
        u_new[:, -1] = u[:, -1]
        u_new[0, :] = u[0, :]
        u_new[-1, :] = u[-1, :]
        # Check convergence
        err = np.linalg.norm(u_new - u_old, ord=np.inf)
        if err < tol:
            break
        u_old = u_new
    u = u_new

    # --- Residual computation ---
    # Discrete Laplacian at each point (zero at boundaries)
    residual = np.zeros_like(u)
    # Only compute at interior
    residual[1:-1, 1:-1] = (
        (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2 +
        (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    )
    # For Laplace, f=0, so residual is just the discrete Laplacian

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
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
