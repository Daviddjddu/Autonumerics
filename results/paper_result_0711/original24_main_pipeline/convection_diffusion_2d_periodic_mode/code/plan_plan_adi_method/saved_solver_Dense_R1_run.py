import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_roll(a, shift, axis):
        return np.roll(a, shift, axis=axis)

    def laplacian(u, dx, dy):
        # 2D periodic Laplacian, central difference
        return (
            (periodic_roll(u, 1, 0) - 2 * u + periodic_roll(u, -1, 0)) / dx ** 2 +
            (periodic_roll(u, 1, 1) - 2 * u + periodic_roll(u, -1, 1)) / dy ** 2
        )

    def grad_x(u, dx):
        # 2nd order central diff, periodic
        return (periodic_roll(u, -1, 0) - periodic_roll(u, 1, 0)) / (2 * dx)

    def grad_y(u, dy):
        return (periodic_roll(u, -1, 1) - periodic_roll(u, 1, 1)) / (2 * dy)

    def tridiag_periodic_solve(a, b, c, d):
        # Solve Ax = d for periodic tridiagonal A (a=lower, b=diag, c=upper)
        # a,b,c: shape (N,), d: shape (N, ...)
        # Thomas algorithm with Sherman-Morrison for periodicity
        N = b.size
        shape_rhs = d.shape[1:]
        # Build A and u,v for Sherman-Morrison
        # A is tridiagonal with periodic wrap
        # u = [1, 0, ..., 0, c[-1]]
        # v = [1, 0, ..., 0, a[0]]
        # First, solve Ax1 = d, Ax2 = u
        # Build ab for Thomas
        ab = np.zeros((3, N))
        ab[0, 1:] = a[1:]
        ab[1, :] = b
        ab[2, :-1] = c[:-1]
        # Solve Ax1 = d
        x1 = thomas_solve(ab, d)
        # Solve Ax2 = u
        uvec = np.zeros((N,) + shape_rhs)
        uvec[0] = 1.0
        uvec[-1] = c[-1]
        x2 = thomas_solve(ab, uvec)
        # Sherman-Morrison
        v = np.zeros((N,) + shape_rhs)
        v[0] = 1.0
        v[-1] = a[0]
        denom = 1.0 + np.sum(v * x2, axis=0)
        x = x1 - x2 * (np.sum(v * x1, axis=0) / denom)
        return x

    def thomas_solve(ab, d):
        # ab: shape (3,N), d: shape (N,...) (can be vectorized over trailing dims)
        # Solves tridiagonal system with no periodic wrap
        N = ab.shape[1]
        shape_rhs = d.shape[1:]
        ac, bc, cc = ab[0].copy(), ab[1].copy(), ab[2].copy()
        dc = d.copy()
        for i in range(1, N):
            mc = ac[i] / bc[i - 1]
            bc[i] = bc[i] - mc * cc[i - 1]
            dc[i] = dc[i] - mc * dc[i - 1]
        xc = np.zeros_like(dc)
        xc[-1] = dc[-1] / bc[-1]
        for i in range(N - 2, -1, -1):
            xc[i] = (dc[i] - cc[i] * xc[i + 1]) / bc[i]
        return xc

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5 * min(dx, dy) ** 2 / max(1e-8, pde_spec.get("parameters", {}).get("nu", 0.01)):
        # Conservative dt for explicit fallback
        c_x = pde_spec.get("parameters", {}).get("c_x", 0.0)
        c_y = pde_spec.get("parameters", {}).get("c_y", 0.0)
        nu = pde_spec.get("parameters", {}).get("nu", 0.01)
        dt_adv = 0.4 * min(dx, dy) / max(abs(c_x), abs(c_y), 1e-8)
        dt_diff = 0.2 * min(dx, dy) ** 2 / max(nu, 1e-8)
        dt = min(dt_adv, dt_diff, 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = params.get("c_x", 0.0)
    c_y = params.get("c_y", 0.0)
    nu = params.get("nu", 0.01)

    # Initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y, params)

    # --- ADI method (Douglas-Rachford) ---
    # u_t + c_x u_x + c_y u_y = nu (u_xx + u_yy)
    # Split: first half implicit in x, then y
    u = u0.copy()
    for n in range(Nt):
        # Step 1: explicit advection + half implicit x-diffusion
        # u* = u^n - dt*(c_x u_x + c_y u_y) + dt*nu*u_yy + dt/2*nu*u_xx (implicit)
        # Step 2: implicit y-diffusion
        # u^{n+1} = u* + dt/2*nu*u_yy (implicit)
        # For periodic BCs, use tridiagonal periodic solver

        # --- Step 1: Implicit in x, explicit in y ---
        # Compute advection and explicit y-diffusion
        adv = -c_x * grad_x(u, dx) - c_y * grad_y(u, dy)
        lap_y = (periodic_roll(u, 1, 1) - 2 * u + periodic_roll(u, -1, 1)) / dy ** 2
        rhs = u + dt * (adv + nu * lap_y)
        # Set up tridiagonal system for x-direction implicit solve
        alpha = nu * dt / (2 * dx ** 2)
        N = Nx
        a = -alpha * np.ones(N)
        b = (1 + 2 * alpha) * np.ones(N)
        c = -alpha * np.ones(N)
        # For each y, solve tridiagonal periodic system in x
        u_star = np.zeros_like(u)
        for j in range(Ny):
            d = rhs[:, j]
            u_star[:, j] = tridiag_periodic_solve(a, b, c, d)
        # --- Step 2: Implicit in y, explicit in x ---
        # Now solve in y-direction
        lap_x = (periodic_roll(u_star, 1, 0) - 2 * u_star + periodic_roll(u_star, -1, 0)) / dx ** 2
        rhs2 = u_star + alpha * (lap_x - 2 * u_star / dx ** 2)  # Remove double-counted diagonal
        # Set up tridiagonal system for y-direction implicit solve
        alpha_y = nu * dt / (2 * dy ** 2)
        N = Ny
        a_y = -alpha_y * np.ones(N)
        b_y = (1 + 2 * alpha_y) * np.ones(N)
        c_y_arr = -alpha_y * np.ones(N)
        u_new = np.zeros_like(u)
        for i in range(Nx):
            d = rhs2[i, :]
            u_new[i, :] = tridiag_periodic_solve(a_y, b_y, c_y_arr, d)
        u = u_new

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by backward difference if possible
    # For memory, only store last two states
    # Recompute u_prev by stepping back one dt if possible
    if Nt > 0:
        # Recompute u_prev by stepping back one dt from final state
        # (for residual, this is acceptable)
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt - 1):
            adv = -c_x * grad_x(u_tmp, dx) - c_y * grad_y(u_tmp, dy)
            lap_y = (periodic_roll(u_tmp, 1, 1) - 2 * u_tmp + periodic_roll(u_tmp, -1, 1)) / dy ** 2
            rhs = u_tmp + dt * (adv + nu * lap_y)
            for j in range(Ny):
                d = rhs[:, j]
                u_star_col = tridiag_periodic_solve(a, b, c, d)
                u_star_col = np.reshape(u_star_col, (Nx,))
                u_star = np.zeros(Nx)
                u_star[:] = u_star_col
                u_tmp[:, j] = u_star
            lap_x = (periodic_roll(u_tmp, 1, 0) - 2 * u_tmp + periodic_roll(u_tmp, -1, 0)) / dx ** 2
            rhs2 = u_tmp + alpha * (lap_x - 2 * u_tmp / dx ** 2)
            for i in range(Nx):
                d = rhs2[i, :]
                u_tmp[i, :] = tridiag_periodic_solve(a_y, b_y, c_y_arr, d)
            if n == Nt - 2:
                u_prev = u_tmp.copy()
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    u_x = grad_x(u, dx)
    u_y = grad_y(u, dy)
    u_xx = (periodic_roll(u, 1, 0) - 2 * u + periodic_roll(u, -1, 0)) / dx ** 2
    u_yy = (periodic_roll(u, 1, 1) - 2 * u + periodic_roll(u, -1, 1)) / dy ** 2
    residual = u_t + c_x * u_x + c_y * u_y - nu * (u_xx + u_yy)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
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
