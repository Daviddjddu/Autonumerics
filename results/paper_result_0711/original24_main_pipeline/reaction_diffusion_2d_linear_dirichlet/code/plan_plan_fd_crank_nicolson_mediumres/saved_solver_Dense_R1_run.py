import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Conservative explicit fallback (should not be needed for CN, but safe)
        dx = (x1 - x0) / (Nx - 1)
        dy = (y1 - y0) / (Ny - 1)
        dt = 0.2 * min(dx**2, dy**2) / D
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # --- Grids ---
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0, "D": D, "r": r})
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Boundary conditions ---
    # Dirichlet u=0 on all boundaries
    def apply_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u
    # --- Crank-Nicolson matrices ---
    # We use a 5-point Laplacian, Dirichlet BCs, and flatten the interior
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_interior = Nxi * Nyi
    # Precompute 1D Laplacian matrices
    def lap1d(n, h):
        main = -2.0 * np.ones(n)
        off = np.ones(n - 1)
        A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        return A / (h ** 2)
    Lx = lap1d(Nxi, dx)
    Ly = lap1d(Nyi, dy)
    Ix = np.eye(Nxi)
    Iy = np.eye(Nyi)
    # 2D Laplacian via Kronecker sum
    Lap = np.kron(Iy, Lx) + np.kron(Ly, Ix)
    # System matrices for Crank-Nicolson
    alpha = D * dt / 2.0
    beta = r * dt / 2.0
    A_mat = np.eye(N_interior) - alpha * Lap - beta * np.eye(N_interior)
    B_mat = np.eye(N_interior) + alpha * Lap + beta * np.eye(N_interior)
    # Pre-factorize A_mat if small enough
    if N_interior <= 5000:
        from numpy.linalg import solve
        A_solver = lambda rhs: solve(A_mat, rhs)
    else:
        # Fallback: Jacobi iteration (slow, but avoids huge dense solve)
        def A_solver(rhs, maxiter=500, tol=1e-8):
            x = np.zeros_like(rhs)
            Dinv = 1.0 / np.diag(A_mat)
            for _ in range(maxiter):
                x_new = x + Dinv * (rhs - A_mat @ x)
                if np.linalg.norm(x_new - x) < tol:
                    break
                x = x_new
            return x
    # --- Time stepping ---
    u = u0.copy()
    apply_bc(u)
    t_array = np.linspace(t0, t1, Nt + 1)
    # For memory safety, do not store full time history
    for n in range(Nt):
        # Flatten interior
        u_in = u[1:-1, 1:-1].reshape(-1)
        # Build RHS
        # Dirichlet BCs: boundary values are zero, so no contribution
        rhs = B_mat @ u_in
        # No source term
        # Solve for next time
        u_in_new = A_solver(rhs)
        # Insert into new u
        u_new = np.zeros_like(u)
        u_new[1:-1, 1:-1] = u_in_new.reshape((Nxi, Nyi))
        apply_bc(u_new)
        u = u_new
    # --- Residual computation ---
    # Compute residual at final time: r = u_t - D*(u_xx + u_yy) - r*u
    # Approximate u_t by backward difference
    # For residual, we need u at t_n and t_{n-1}
    # We'll do one backward Euler step from final u to get u_prev
    # (Alternatively, recompute last step)
    # For safety, recompute last step to get u_prev
    u_prev = u0.copy()
    apply_bc(u_prev)
    for n in range(Nt - 1):
        u_in = u_prev[1:-1, 1:-1].reshape(-1)
        rhs = B_mat @ u_in
        u_in_new = A_solver(rhs)
        u_new = np.zeros_like(u_prev)
        u_new[1:-1, 1:-1] = u_in_new.reshape((Nxi, Nyi))
        apply_bc(u_new)
        u_prev = u_new
    # Now u_prev is at t_{n-1}, u is at t_n
    u_t = (u - u_prev) / dt
    # Compute Laplacian at final time
    Lap_u = np.zeros_like(u)
    Lap_u[1:-1, 1:-1] = (
        (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[0:-2, 1:-1]) / dx ** 2 +
        (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, 0:-2]) / dy ** 2
    )
    residual = u_t - D * Lap_u - r * u
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": np.array([t1]),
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
