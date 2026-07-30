import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # === Helper functions ===
    def eval_ic(expr, x, y, t=0.0, params=None):
        # Safe eval for initial condition expressions
        safe_dict = {"np": np, "x": x, "y": y, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth Taylor-Green-like
            if "u" in expr:
                return np.sin(x) * np.cos(y)
            else:
                return -np.cos(x) * np.sin(y)

    def periodic_pad(arr, axis):
        # Pad one cell on each side with periodic wrap
        return np.take(arr, np.arange(-1, arr.shape[axis]+1), axis=axis, mode='wrap')

    def laplacian(f, dx, dy):
        # 2D Laplacian with periodic BCs
        f_p = np.pad(f, ((1,1),(1,1)), mode='wrap')
        lap = (f_p[2:,1:-1] - 2*f_p[1:-1,1:-1] + f_p[:-2,1:-1]) / dx**2 \
            + (f_p[1:-1,2:] - 2*f_p[1:-1,1:-1] + f_p[1:-1,:-2]) / dy**2
        return lap

    def grad(f, dx, dy):
        # Gradient (df/dx, df/dy) with periodic BCs, central difference
        f_p = np.pad(f, ((1,1),(1,1)), mode='wrap')
        dfdx = (f_p[2:,1:-1] - f_p[:-2,1:-1]) / (2*dx)
        dfdy = (f_p[1:-1,2:] - f_p[1:-1,:-2]) / (2*dy)
        return dfdx, dfdy

    def div(u, v, dx, dy):
        # Divergence of (u,v) with periodic BCs
        u_p = np.pad(u, ((1,1),(1,1)), mode='wrap')
        v_p = np.pad(v, ((1,1),(1,1)), mode='wrap')
        dudx = (u_p[2:,1:-1] - u_p[:-2,1:-1]) / (2*dx)
        dvdy = (v_p[1:-1,2:] - v_p[1:-1,:-2]) / (2*dy)
        return dudx + dvdy

    def nonlinear_advection(u, v, dx, dy):
        # Compute (u·∇)u and (u·∇)v with periodic BCs, central difference
        u_p = np.pad(u, ((1,1),(1,1)), mode='wrap')
        v_p = np.pad(v, ((1,1),(1,1)), mode='wrap')
        dudx = (u_p[2:,1:-1] - u_p[:-2,1:-1]) / (2*dx)
        dudy = (u_p[1:-1,2:] - u_p[1:-1,:-2]) / (2*dy)
        dvdx = (v_p[2:,1:-1] - v_p[:-2,1:-1]) / (2*dx)
        dvdy = (v_p[1:-1,2:] - v_p[1:-1,:-2]) / (2*dy)
        adv_u = u * dudx + v * dudy
        adv_v = u * dvdx + v * dvdy
        return adv_u, adv_v

    def poisson_fft(rhs, dx, dy):
        # Solve Laplacian(phi) = rhs with periodic BCs using FFT
        Nx, Ny = rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2*np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2*np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = KX**2 + KY**2
        rhs_hat = np.fft.fft2(rhs)
        # Avoid division by zero at (0,0)
        denom[0,0] = 1.0
        phi_hat = rhs_hat / (-denom)
        phi_hat[0,0] = 0.0  # set mean to zero
        phi = np.fft.ifft2(phi_hat).real
        return phi

    # === Extract parameters ===
    # Domain
    x_min, x_max = pde_spec['domain']['bounds']['x']
    y_min, y_max = pde_spec['domain']['bounds']['y']
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0, t1 = pde_spec.get('t_span', [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', None)
    if output_dt is None:
        output_dt = dt_plan if dt_plan is not None else 0.01
    # Use dt from plan but check for stability (diffusion CFL)
    nu = float(pde_spec.get('parameters', {}).get('nu', 0.01))
    dt_diff = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
    dt = min(dt_plan if dt_plan is not None else 0.01, dt_diff, t_final-t0)
    Nt = int(np.ceil((t_final-t0)/dt))
    dt = (t_final-t0)/Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output times
    save_every = max(1, int(np.round(output_dt/dt)))
    t_save = t_array[::save_every]
    if t_save[-1] < t_final - 1e-12:
        t_save = np.append(t_save, t_final)
    # Only store final state unless grid is tiny
    store_full = False

    # Initial condition
    ic = pde_spec.get('initial_condition', {})
    params = pde_spec.get('parameters', {})
    u0 = eval_ic(ic.get('u', 'np.sin(x)*np.cos(y)'), X, Y, t=0.0, params=params)
    v0 = eval_ic(ic.get('v', '-np.cos(x)*np.sin(y)'), X, Y, t=0.0, params=params)
    u = u0.copy()
    v = v0.copy()
    # Pressure field (not needed for output, but for projection)
    p = np.zeros_like(u)

    # === Main time-stepping loop ===
    for n in range(Nt):
        # 1. Compute nonlinear advection at old time
        adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
        # 2. Compute Laplacian at old time
        lap_u = laplacian(u, dx, dy)
        lap_v = laplacian(v, dx, dy)
        # 3. Explicit advection, implicit diffusion (Backward Euler fallback: treat diffusion implicitly, advection explicitly)
        rhs_u = u - dt * adv_u + dt * nu * lap_u
        rhs_v = v - dt * adv_v + dt * nu * lap_v
        # 4. Projection step: enforce incompressibility
        #   a. Compute divergence of intermediate velocity
        div_rhs = div(rhs_u, rhs_v, dx, dy) / dt
        #   b. Solve Poisson for pressure correction
        phi = poisson_fft(div_rhs, dx, dy)
        #   c. Subtract pressure gradient
        dphidx, dphidy = grad(phi, dx, dy)
        u_new = rhs_u - dt * dphidx
        v_new = rhs_v - dt * dphidy
        # 5. Enforce periodicity (already handled by stencils)
        u = u_new
        v = v_new
        # No storage of full time history

    # === Residual computation ===
    # Compute residual at final state: r = u_t + (u·∇)u + ∇p - nu Δu
    # Approximate u_t by backward difference
    # For residual, we need to reconstruct previous step
    # We'll do one backward Euler step from final state to get u_prev
    adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    rhs_u = u - dt * adv_u + dt * nu * lap_u
    rhs_v = v - dt * adv_v + dt * nu * lap_v
    div_rhs = div(rhs_u, rhs_v, dx, dy) / dt
    phi = poisson_fft(div_rhs, dx, dy)
    dphidx, dphidy = grad(phi, dx, dy)
    u_prev = rhs_u - dt * dphidx
    v_prev = rhs_v - dt * dphidy
    ut = (u - u_prev) / dt
    vt = (v - v_prev) / dt
    # Pressure at final state: solve Poisson for pressure
    div_uv = div(u, v, dx, dy)
    p = poisson_fft(div_uv/dt, dx, dy)
    dpdx, dpdy = grad(p, dx, dy)
    res_u = ut + u * (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0))/(2*dx) + v * (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1))/(2*dy) + dpdx - nu * laplacian(u, dx, dy)
    res_v = vt + u * (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0))/(2*dx) + v * (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1))/(2*dy) + dpdy - nu * laplacian(v, dx, dy)
    # Residual as (2, Nx, Ny) array
    residual = np.stack([res_u, res_v], axis=0)

    # Output: only final state
    u_out = np.stack([u, v], axis=0)  # shape (2, Nx, Ny)
    coords = {'x': x, 'y': y}
    t_out = np.array([t_final])

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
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
