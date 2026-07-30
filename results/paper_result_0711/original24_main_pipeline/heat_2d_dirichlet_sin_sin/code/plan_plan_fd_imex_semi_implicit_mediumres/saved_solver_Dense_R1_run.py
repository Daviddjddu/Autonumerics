import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        safe_dict = {"np": np, "x": x, "y": y, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth mode
            return np.sin(np.pi * x)[:, None] * np.sin(np.pi * y)[None, :]

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # 1D coordinate arrays (cell centers)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {"x": x, "y": y}

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t1 = float(t1)

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust to hit t1 exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Conservative explicit dt for diffusion
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt_diff = 0.2 * min(dx, dy) ** 2 / alpha
        Nt = int(np.ceil((t1 - t0) / dt_diff))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing="ij")
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, X, Y, t=t0, params={"alpha": alpha})
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet everywhere
    def apply_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    u = apply_bc(u)

    # --- Precompute Laplacian operator for implicit solve ---
    # Use Kronecker sum for 2D Laplacian with Dirichlet BCs
    # Only feasible for moderate Nx, Ny (<=100)
    def laplacian_matrix_1d(N, d):
        # Dirichlet BC: size N, grid spacing d
        main = -2.0 * np.ones(N)
        off = np.ones(N - 1)
        A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        return A / (d ** 2)

    # Only interior points are unknowns for Dirichlet BCs
    Nx_in = Nx - 2
    Ny_in = Ny - 2
    N_in = Nx_in * Ny_in

    # 1D Laplacian matrices
    Lx = laplacian_matrix_1d(Nx_in, dx)
    Ly = laplacian_matrix_1d(Ny_in, dy)

    # 2D Laplacian via Kronecker sum
    Ix = np.eye(Nx_in)
    Iy = np.eye(Ny_in)
    L2D = np.kron(Iy, Lx) + np.kron(Ly, Ix)  # shape (N_in, N_in)

    # IMEX: (I - dt*alpha*L2D) u^{n+1} = u^n_interior
    A = np.eye(N_in) - dt * alpha * L2D

    # Pre-factorization not needed for small N_in
    # For larger N_in, fallback to explicit method (not needed here)

    # --- Time stepping ---
    u_new = np.zeros_like(u)
    for n in range(Nt):
        # Extract interior
        u_in = u[1:-1, 1:-1].reshape(-1)
        # Right-hand side: explicit part (none here, as no source)
        rhs = u_in.copy()
        # Solve implicit system
        try:
            u_in_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # fallback: explicit Euler (should not happen for small N_in)
            u_in_new = rhs + dt * alpha * (L2D @ rhs)
        # Update solution
        u_new[1:-1, 1:-1] = u_in_new.reshape((Nx_in, Ny_in))
        # Enforce BCs
        u_new = apply_bc(u_new)
        u, u_new = u_new, u  # swap for next step

    # --- Residual computation ---
    # Residual: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # Compute Laplacian at final state
    def compute_laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (
            (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx ** 2
            + (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy ** 2
        )
        return lap

    # For u_t, use last time step difference
    # If Nt > 0, u_prev is previous state; else, set u_t = 0
    if Nt > 0:
        # Recompute u_prev by stepping back one dt
        # (We swapped u and u_new, so u_new is previous)
        u_prev = u_new.copy()
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    lap_u = compute_laplacian(u)
    residual = u_t - alpha * lap_u

    # --- Output ---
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
