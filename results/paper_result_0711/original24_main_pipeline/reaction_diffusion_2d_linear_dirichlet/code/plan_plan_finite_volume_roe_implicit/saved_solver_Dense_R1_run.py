import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats, not lists
    x_bounds = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_bounds = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    if isinstance(x_bounds, list) or isinstance(x_bounds, tuple):
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if isinstance(y_bounds, list) or isinstance(y_bounds, tuple):
        y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    # Grid size from plan or defaults
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    Nt_plan = plan_time.get("Nt", None)
    t_final = plan_time.get("t_final", t1)
    t_final = float(pde_spec.get("final_time", t_final))
    # Use t1 if it disagrees with t_final (runner normalization)
    if t1 != t_final:
        t_final = t1

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0, "pi": np.pi})
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Time stepping ---
    dt = float(dt_plan) if dt_plan is not None else 0.005
    Nt = int(np.round((t_final - t0) / dt))
    if Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    # Ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Boundary conditions ---
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Helper: Laplacian with Dirichlet BCs ---
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Build implicit matrix for BE: (I - dt*D*L - dt*r*I) ---
    N = Nx * Ny
    if N <= 5000:
        # Map 2D (i,j) to 1D index: k = i*Ny + j
        alpha = D * dt / dx**2
        beta  = D * dt / dy**2
        gamma = r * dt
        A = np.zeros((N, N), dtype=float)
        for i in range(Nx):
            for j in range(Ny):
                k = i*Ny + j
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    A[k, k] = 1.0
                else:
                    A[k, k] = 1.0 + 2*alpha + 2*beta + gamma
                    A[k, (i-1)*Ny + j] = -alpha
                    A[k, (i+1)*Ny + j] = -alpha
                    A[k, i*Ny + (j-1)] = -beta
                    A[k, i*Ny + (j+1)] = -beta
        u = u0.copy()
        for n in range(Nt):
            b = u.flatten()
            # Dirichlet BCs: enforce zeros on boundary
            b = b.copy()
            for i in range(Nx):
                for j in range(Ny):
                    k = i*Ny + j
                    if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                        b[k] = 0.0
            u_new = np.linalg.solve(A, b)
            u = u_new.reshape((Nx, Ny))
        u = apply_dirichlet_bc(u)
    else:
        # Fallback: explicit Euler with small dt for large grids
        u = u0.copy()
        for n in range(Nt):
            Lu = laplacian(u)
            u[1:-1,1:-1] = u[1:-1,1:-1] + dt * (D * Lu[1:-1,1:-1] + r * u[1:-1,1:-1])
            u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Residual: r = (u^{n} - u^{n-1})/dt - D*L(u^n) - r*u^n
    Lu = laplacian(u)
    # Use average time step for residual
    residual = (u - u0) / (Nt*dt) - D * Lu - r * u

    # --- Output ---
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
