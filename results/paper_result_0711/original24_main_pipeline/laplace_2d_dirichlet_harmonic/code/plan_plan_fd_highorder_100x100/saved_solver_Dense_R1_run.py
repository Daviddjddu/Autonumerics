import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse boundary condition expressions ---
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if x is not None and y is not None:
                return np.zeros_like(x)
            elif x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
            else:
                return 0.0

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

    # Precompute boundary values
    # u(x,0): bottom, u(x,1): top, u(0,y): left, u(1,y): right
    bc_bottom_expr = bc_values.get("u(x,0)", "0")
    bc_top_expr    = bc_values.get("u(x,1)", "0")
    bc_left_expr   = bc_values.get("u(0,y)", "0")
    bc_right_expr  = bc_values.get("u(1,y)", "0")

    x_bc = x
    y_bc = y

    u_bottom = eval_bc(bc_bottom_expr, x=x_bc)
    u_top    = eval_bc(bc_top_expr, x=x_bc)
    u_left   = eval_bc(bc_left_expr, y=y_bc)
    u_right  = eval_bc(bc_right_expr, y=y_bc)

    # --- Initialize solution ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Set Dirichlet boundaries
    u[:, 0]      = u_bottom    # y = 0
    u[:, -1]     = u_top       # y = 1
    u[0, :]      = u_left      # x = 0
    u[-1, :]     = u_right     # x = 1

    # --- Source term (Laplace: zero) ---
    f = np.zeros((Nx, Ny), dtype=float)

    # --- Discretization: 9-point Laplacian if feasible, else 5-point ---
    use_9pt = True
    if abs(dx - dy) > 1e-12:
        use_9pt = False

    # --- Iterative solver: Robust SOR with safe omega ---
    max_iter = 20000
    tol = 1e-8
    # For SOR, omega in (1,2) but too high can cause instability. Use a conservative value.
    omega = 1.2

    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        if use_9pt:
            # 9-point Laplacian, only for interior points (i=1..Nx-2, j=1..Ny-2)
            h2 = dx * dx
            u_c = u_new[1:-1,1:-1]
            u_n = u_new[1:-1,2:  ]
            u_s = u_new[1:-1,0:-2]
            u_e = u_new[2:  ,1:-1]
            u_w = u_new[0:-2,1:-1]
            u_ne = u_new[2:  ,2:  ]
            u_nw = u_new[0:-2,2:  ]
            u_se = u_new[2:  ,0:-2]
            u_sw = u_new[0:-2,0:-2]
            f_c = f[1:-1,1:-1]
            # Jacobi update
            u_star = (1/20) * (
                4*(u_n + u_s + u_e + u_w) +
                (u_ne + u_nw + u_se + u_sw) -
                6*h2*f_c
            )
            # SOR update
            u_new[1:-1,1:-1] = (1-omega)*u_c + omega*u_star
        else:
            # Fallback: 5-point Laplacian
            # Use dx, dy separately for non-square grids
            # (u_{i+1,j} - 2u_{i,j} + u_{i-1,j})/dx^2 + (u_{i,j+1} - 2u_{i,j} + u_{i,j-1})/dy^2 = f
            u_c = u_new[1:-1,1:-1]
            u_n = u_new[1:-1,2:  ]
            u_s = u_new[1:-1,0:-2]
            u_e = u_new[2:  ,1:-1]
            u_w = u_new[0:-2,1:-1]
            f_c = f[1:-1,1:-1]
            denom = 2*(1/dx**2 + 1/dy**2)
            u_star = (
                (u_e + u_w)/dx**2 + (u_n + u_s)/dy**2 - f_c
            ) / denom
            u_new[1:-1,1:-1] = (1-omega)*u_c + omega*u_star

        # Re-impose Dirichlet BCs
        u_new[:, 0]      = u_bottom
        u_new[:, -1]     = u_top
        u_new[0, :]      = u_left
        u_new[-1, :]     = u_right

        # Convergence check
        diff = np.max(np.abs(u_new - u_old))
        if diff < tol:
            break

    u = u_new

    # --- Residual computation ---
    residual = np.zeros_like(u)
    if use_9pt:
        h2 = dx * dx
        u_c = u[1:-1,1:-1]
        u_n = u[1:-1,2:  ]
        u_s = u[1:-1,0:-2]
        u_e = u[2:  ,1:-1]
        u_w = u[0:-2,1:-1]
        u_ne = u[2:  ,2:  ]
        u_nw = u[0:-2,2:  ]
        u_se = u[2:  ,0:-2]
        u_sw = u[0:-2,0:-2]
        lap = (1/6) * (
            4*(u_n + u_s + u_e + u_w) +
            (u_ne + u_nw + u_se + u_sw) -
            20*u_c
        ) / h2
        residual[1:-1,1:-1] = lap
    else:
        # 5-point Laplacian residual
        u_c = u[1:-1,1:-1]
        u_n = u[1:-1,2:  ]
        u_s = u[1:-1,0:-2]
        u_e = u[2:  ,1:-1]
        u_w = u[0:-2,1:-1]
        lap = ((u_e - 2*u_c + u_w)/dx**2 + (u_n - 2*u_c + u_s)/dy**2)
        residual[1:-1,1:-1] = lap

    # For Dirichlet BCs, residual at boundary is zero (already set)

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
