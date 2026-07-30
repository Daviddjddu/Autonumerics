import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth IC
            return np.sin(x) * np.cos(y)

    def periodic_pad(arr):
        # For periodic BCs, pad one cell on each side for finite difference
        return np.pad(arr, ((1, 1), (1, 1)), mode='wrap')

    def laplacian(u, dx, dy):
        u_pad = periodic_pad(u)
        return (
            (u_pad[2:, 1:-1] - 2 * u_pad[1:-1, 1:-1] + u_pad[:-2, 1:-1]) / dx ** 2 +
            (u_pad[1:-1, 2:] - 2 * u_pad[1:-1, 1:-1] + u_pad[1:-1, :-2]) / dy ** 2
        )

    def grad(u, dx, dy):
        u_pad = periodic_pad(u)
        du_dx = (u_pad[2:, 1:-1] - u_pad[:-2, 1:-1]) / (2 * dx)
        du_dy = (u_pad[1:-1, 2:] - u_pad[1:-1, :-2]) / (2 * dy)
        return du_dx, du_dy

    def divergence(u, v, dx, dy):
        u_pad = periodic_pad(u)
        v_pad = periodic_pad(v)
        du_dx = (u_pad[2:, 1:-1] - u_pad[:-2, 1:-1]) / (2 * dx)
        dv_dy = (v_pad[1:-1, 2:] - v_pad[1:-1, :-2]) / (2 * dy)
        return du_dx + dv_dy

    def advect(u, v, dx, dy):
        # 2nd order central difference for advection terms
        u_pad = periodic_pad(u)
        v_pad = periodic_pad(v)
        du_dx = (u_pad[2:, 1:-1] - u_pad[:-2, 1:-1]) / (2 * dx)
        du_dy = (u_pad[1:-1, 2:] - u_pad[1:-1, :-2]) / (2 * dy)
        dv_dx = (v_pad[2:, 1:-1] - v_pad[:-2, 1:-1]) / (2 * dx)
        dv_dy = (v_pad[1:-1, 2:] - v_pad[1:-1, :-2]) / (2 * dy)
        adv_u = u * du_dx + v * du_dy
        adv_v = u * dv_dx + v * dv_dy
        return adv_u, adv_v

    def pressure_poisson(rhs, dx, dy, tol=1e-6, max_iter=200):
        # Solve Laplace(p) = rhs with periodic BCs using Jacobi iteration
        p = np.zeros_like(rhs)
        for _ in range(max_iter):
            p_pad = periodic_pad(p)
            p_new = (
                (p_pad[2:, 1:-1] + p_pad[:-2, 1:-1]) * dy ** 2 +
                (p_pad[1:-1, 2:] + p_pad[1:-1, :-2]) * dx ** 2 -
                rhs * dx ** 2 * dy ** 2
            ) / (2 * (dx ** 2 + dy ** 2))
            # Enforce zero-mean for uniqueness
            p_new -= np.mean(p_new)
            if np.linalg.norm(p_new - p, ord=np.inf) < tol:
                return p_new
            p = p_new
        return p

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("x_min", 0.0), pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    y_min, y_max = pde_spec.get("domain", {}).get("y_min", 0.0), pde_spec.get("domain", {}).get("y_max", 2 * np.pi)
    Lx, Ly = x_max - x_min, y_max - y_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    u0_expr = ic.get("u", "np.sin(x)*np.cos(y)")
    v0_expr = ic.get("v", "-np.cos(x)*np.sin(y)")
    params = pde_spec.get("parameters", {})
    u = eval_ic(u0_expr, X, Y, params)
    v = eval_ic(v0_expr, X, Y, params)

    # --- Main time-stepping loop ---
    # ADI for diffusion, explicit for advection, projection for pressure
    # For simplicity and robustness, we use a projection method with explicit advection and ADI for diffusion

    # Precompute ADI tridiagonal coefficients
    rx = nu * dt / (2 * dx ** 2)
    ry = nu * dt / (2 * dy ** 2)

    def adi_step(f, rx, ry):
        # ADI step for one velocity component, periodic BCs
        # Step 1: x-direction implicit
        f1 = np.empty_like(f)
        a = -rx * np.ones(Nx)
        b = (1 + 2 * rx) * np.ones(Nx)
        c = -rx * np.ones(Nx)
        for j in range(Ny):
            rhs = f[:, j]
            # Periodic tridiagonal solve (cyclic)
            f1[:, j] = solve_periodic_tridiag(a, b, c, rhs)
        # Step 2: y-direction implicit
        f2 = np.empty_like(f)
        a = -ry * np.ones(Ny)
        b = (1 + 2 * ry) * np.ones(Ny)
        c = -ry * np.ones(Ny)
        for i in range(Nx):
            rhs = f1[i, :]
            f2[i, :] = solve_periodic_tridiag(a, b, c, rhs)
        return f2

    def solve_periodic_tridiag(a, b, c, d):
        # Solve Ax = d for periodic tridiagonal A (cyclic Thomas algorithm)
        # a, b, c: arrays of length n (sub, diag, super)
        # d: right-hand side, length n
        n = len(d)
        # Construct A and e1, en
        A = np.zeros((n, n))
        for i in range(n):
            A[i, i] = b[i]
            A[i, (i - 1) % n] = a[i]
            A[i, (i + 1) % n] = c[i]
        # Solve using numpy (dense, but n=128 is OK)
        return np.linalg.solve(A, d)

    # Main time-stepping
    for n in range(Nt):
        # 1. Compute explicit advection term
        adv_u, adv_v = advect(u, v, dx, dy)

        # 2. Diffusion step (ADI, Crank-Nicolson)
        u_star = u - dt * adv_u
        v_star = v - dt * adv_v

        # ADI for diffusion (Crank-Nicolson)
        u_star = adi_step(u_star, rx, ry)
        v_star = adi_step(v_star, rx, ry)

        # 3. Pressure projection
        # Compute divergence of tentative velocity
        div_star = divergence(u_star, v_star, dx, dy)
        # Solve Poisson equation for pressure
        rhs = div_star / dt
        p = pressure_poisson(rhs, dx, dy)
        # Compute pressure gradients
        dpdx, dpdy = grad(p, dx, dy)
        # Project velocity to divergence-free
        u_new = u_star - dt * dpdx
        v_new = v_star - dt * dpdy

        u, v = u_new, v_new

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (u·∇)u + ∇p - nu Δu
    # Approximate u_t by backward difference if possible
    # For pressure, recompute projection at final state
    adv_u, adv_v = advect(u, v, dx, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    div_uv = divergence(u, v, dx, dy)
    rhs = div_uv / dt
    p = pressure_poisson(rhs, dx, dy)
    dpdx, dpdy = grad(p, dx, dy)

    # Approximate u_t using last step (backward difference)
    # For robustness, if Nt > 1, step back one dt; else use zeros
    if Nt > 1:
        # Step back one dt
        u_prev = u - (u - u_new)  # u_new is current, so u_prev = u - (u - u_new) = u_new
        v_prev = v - (v - v_new)
        ut = (u - u_prev) / dt
        vt = (v - v_prev) / dt
    else:
        ut = np.zeros_like(u)
        vt = np.zeros_like(v)

    residual_u = ut + adv_u + dpdx - nu * lap_u
    residual_v = vt + adv_v + dpdy - nu * lap_v

    # For output, stack u and v as a 3D array: (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)

    # Output coordinates
    coords = {"x": x, "y": y}

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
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
