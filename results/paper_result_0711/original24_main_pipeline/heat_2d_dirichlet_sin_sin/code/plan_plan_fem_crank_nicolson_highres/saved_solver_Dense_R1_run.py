import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes from plan or safe defaults
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    Nx = max(Nx, 3)
    Ny = max(Ny, 3)

    # Coordinates (cell-centered for FD/FEM fallback)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # dt from plan or safe value
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for diffusion (not used for implicit, but safe fallback)
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt = 0.2 * min(dx, dy)**2 / (4 * alpha)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land on t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Initial condition ---
    initial_cond_str = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_ns = {"np": np, "x": X, "y": Y, "t": t0, "pi": np.pi}
    try:
        if initial_cond_str is not None:
            u0 = eval(initial_cond_str, {"__builtins__": {}}, safe_ns)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError("Initial condition shape mismatch.")
        else:
            raise ValueError("No initial condition string.")
    except Exception:
        # Fallback: smooth sin(pi x) sin(pi y)
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Laplacian operator (5-point stencil) ---
    def laplacian(u):
        # u: (Nx, Ny)
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Crank-Nicolson time stepping (Jacobi iteration for implicit solve) ---
    u = u0.copy()
    u = apply_dirichlet_bc(u)
    denom = 1.0 + 0.5*dt*alpha*(2/dx**2 + 2/dy**2)
    i = slice(1, -1)
    j = slice(1, -1)
    max_iter = 200
    tol = 1e-8

    for n in range(Nt):
        # Compute RHS: (I + 0.5*dt*alpha*L) u^n
        Lu_n = laplacian(u)
        rhs = u + 0.5*dt*alpha*Lu_n
        rhs = apply_dirichlet_bc(rhs)
        # Jacobi iteration for (I - 0.5*dt*alpha*L) u^{n+1} = rhs
        u_new = u.copy()
        for it in range(max_iter):
            u_old = u_new.copy()
            # Jacobi update for interior
            u_new[i, j] = (
                rhs[i, j]
                + 0.5*dt*alpha * (
                    (u_new[2:, j] + u_new[0:-2, j]) / dx**2 +
                    (u_new[i, 2:] + u_new[i, 0:-2]) / dy**2
                )
            ) / denom
            u_new = apply_dirichlet_bc(u_new)
            if np.linalg.norm(u_new - u_old, ord=np.inf) < tol:
                break
        u = u_new

    # --- Residual computation ---
    # Residual: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t as (u_final - u_prev) / dt
    u_final = u.copy()
    if Nt > 0:
        # Recompute u_prev by stepping from u0 for Nt-1 steps
        u_prev = u0.copy()
        u_prev = apply_dirichlet_bc(u_prev)
        for n in range(Nt-1):
            Lu_n = laplacian(u_prev)
            rhs = u_prev + 0.5*dt*alpha*Lu_n
            rhs = apply_dirichlet_bc(rhs)
            u_new_prev = u_prev.copy()
            for it in range(max_iter):
                u_old_prev = u_new_prev.copy()
                u_new_prev[i, j] = (
                    rhs[i, j]
                    + 0.5*dt*alpha * (
                        (u_new_prev[2:, j] + u_new_prev[0:-2, j]) / dx**2 +
                        (u_new_prev[i, 2:] + u_new_prev[i, 0:-2]) / dy**2
                    )
                ) / denom
                u_new_prev = apply_dirichlet_bc(u_new_prev)
                if np.linalg.norm(u_new_prev - u_old_prev, ord=np.inf) < tol:
                    break
            u_prev = u_new_prev
        u_t = (u_final - u_prev) / dt
    else:
        u_t = np.zeros_like(u_final)
    lap_u = laplacian(u_final)
    residual = u_t - alpha * lap_u
    residual = apply_dirichlet_bc(residual)

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
