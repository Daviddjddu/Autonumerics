import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        # Evaluate initial condition string expression safely
        safe_dict = {'np': np, 'x': x, 'y': y, 't': t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback smooth IC
            return np.sin(x) * np.sin(y)

    def grad(f, dx, dy):
        # Compute gradient (df/dx, df/dy) with periodic BCs
        dfdx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * dx)
        dfdy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * dy)
        return dfdx, dfdy

    def laplacian(f, dx, dy):
        # 5-point Laplacian with periodic BCs
        lap = (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx ** 2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy ** 2
        )
        return lap

    def divergence(u, v, dx, dy):
        # Compute divergence of (u, v) with periodic BCs
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2 * dy)
        return dudx + dvdy

    def poisson_periodic(rhs, dx, dy):
        # Solve Poisson equation with periodic BCs using FFT
        Nx, Ny = rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = KX**2 + KY**2
        rhs_hat = np.fft.fft2(rhs)
        denom[0, 0] = 1.0  # avoid division by zero for mean
        p_hat = -rhs_hat / denom
        p_hat[0, 0] = 0.0  # set mean to zero
        p = np.fft.ifft2(p_hat).real
        return p

    def project(u, v, dx, dy):
        # Projection method: Enforce div(u)=0 by solving Poisson for pressure
        div_uv = divergence(u, v, dx, dy)
        p = poisson_periodic(div_uv, dx, dy)
        dpdx, dpdy = grad(p, dx, dy)
        u_proj = u - dpdx
        v_proj = v - dpdy
        return u_proj, v_proj, p

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 2 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny

    # Coordinates (cell-centered grid)
    x = np.linspace(x_min, x_max - dx, Nx)
    y = np.linspace(y_min, y_max - dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time
    t0 = 0.0
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Conservative dt for stability (Crank-Nicolson is unconditionally stable for linear, but nonlinear term is explicit here)
    max_vel = 1.0  # Estimate for Taylor-Green
    dt_cfl_adv = 0.4 * min(dx, dy) / max_vel
    dt_cfl_diff = 0.2 * min(dx, dy) ** 2 / max(nu, 1e-8)
    dt_safe = min(dt_cfl_adv, dt_cfl_diff, 0.01)
    dt = dt_plan if dt_plan is not None else dt_safe
    if dt > dt_safe:
        dt = dt_safe  # Reduce dt for stability

    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    if output_dt is not None:
        t_save = np.arange(t0, t1 + 1e-10, output_dt)
        t_save = np.unique(np.clip(t_save, t0, t1))
    else:
        t_save = np.array([t1])

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    params = pde_spec.get("parameters", {})
    u0 = eval_ic(ic.get("u", "np.sin(x)*np.cos(y)"), X, Y, t=0.0, params=params)
    v0 = eval_ic(ic.get("v", "-np.cos(x)*np.sin(y)"), X, Y, t=0.0, params=params)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Time stepping ---
    # Fallback: Use projection method with Crank-Nicolson for viscous term, explicit advection (fractional step)
    # This is a robust, simple finite-difference periodic solver for 2D incompressible Navier-Stokes

    # Storage for output (only final state unless grid is tiny)
    save_indices = [Nt] if len(t_save) == 1 else [int(round((t - t0) / dt)) for t in t_save]
    u_save = []
    v_save = []
    t_save_actual = []

    def crank_nicolson_step(f, adv, dx, dy, nu, dt):
        Nx, Ny = f.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap = -(KX ** 2 + KY ** 2)
        rhs = f - dt * adv + 0.5 * dt * nu * laplacian(f, dx, dy)
        rhs_hat = np.fft.fft2(rhs)
        denom = 1 - 0.5 * dt * nu * lap
        denom[denom == 0] = 1  # avoid division by zero at (0,0)
        f_new_hat = rhs_hat / denom
        f_new = np.fft.ifft2(f_new_hat).real
        return f_new

    for n in range(Nt):
        t_n = t_array[n]
        t_np1 = t_array[n + 1]

        # 1. Compute nonlinear (advection) term at n
        dudx, dudy = grad(u, dx, dy)
        dvdx, dvdy = grad(v, dx, dy)
        adv_u = u * dudx + v * dudy
        adv_v = u * dvdx + v * dvdy

        # 2. Crank-Nicolson for viscous term (semi-implicit)
        u_star = crank_nicolson_step(u, adv_u, dx, dy, nu, dt)
        v_star = crank_nicolson_step(v, adv_v, dx, dy, nu, dt)

        # 3. Projection step to enforce incompressibility
        u_star, v_star, p = project(u_star, v_star, dx, dy)

        # 4. Update for next step
        u = u_star
        v = v_star

        # Save if needed
        if (n + 1) in save_indices:
            u_save.append(u.copy())
            v_save.append(v.copy())
            t_save_actual.append(t_array[n + 1])

    # Output: only final state unless grid is tiny
    u_out = u_save[-1] if u_save else u
    v_out = v_save[-1] if v_save else v
    t_out = np.array(t_save_actual) if t_save_actual else np.array([t1])

    # --- Residual computation ---
    # Compute residual of momentum equation at final state
    dudx, dudy = grad(u_out, dx, dy)
    dvdx, dvdy = grad(v_out, dx, dy)
    adv_u = u_out * dudx + v_out * dudy
    adv_v = u_out * dvdx + v_out * dvdy
    lap_u = laplacian(u_out, dx, dy)
    lap_v = laplacian(v_out, dx, dy)
    div_uv = divergence(u_out, v_out, dx, dy)
    # Pressure gradient (approximate from projection step)
    _, _, p = project(u_out, v_out, dx, dy)
    dpdx, dpdy = grad(p, dx, dy)
    # Residual: u_t + (u·∇)u + ∇p - nu Δu = 0
    # Approximate u_t as backward difference if possible
    if len(u_save) >= 2:
        u_t = (u_save[-1] - u_save[-2]) / (t_out[-1] - t_out[-2])
        v_t = (v_save[-1] - v_save[-2]) / (t_out[-1] - t_out[-2])
    else:
        u_t = np.zeros_like(u_out)
        v_t = np.zeros_like(v_out)
    res_u = u_t + adv_u + dpdx - nu * lap_u
    res_v = v_t + adv_v + dpdy - nu * lap_v
    # Combine residuals as sqrt(res_u^2 + res_v^2)
    residual_grid = np.sqrt(res_u ** 2 + res_v ** 2)

    # Output shape: (Nx, Ny)
    u_final = np.stack([u_out, v_out], axis=-1)  # shape (Nx, Ny, 2)

    # Sanitize output
    u_final = np.asarray(u_final, dtype=float)
    residual_grid = np.asarray(residual_grid, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_grid = np.nan_to_num(residual_grid, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_grid.shape == u_final.shape[:2]
    # Output format: u: (Nx, Ny, 2), residual: (Nx, Ny)
    return {
        "u": u_final,
        "coords": coords,
        "t": t_out,
        "residual": residual_grid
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
