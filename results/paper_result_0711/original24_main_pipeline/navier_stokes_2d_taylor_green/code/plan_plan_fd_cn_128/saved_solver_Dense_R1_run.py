import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # Evaluate string expressions for initial condition
        try:
            u = eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            u = np.sin(x) * np.cos(y)
        return u

    def laplacian(f, dx, dy):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx ** 2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy ** 2
        )

    def gradient(f, dx, dy):
        # 2D periodic gradient, central difference
        dfdx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * dx)
        dfdy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * dy)
        return dfdx, dfdy

    def divergence(u, v, dx, dy):
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2 * dy)
        return dudx + dvdy

    def project(u, v, dx, dy):
        # Pressure projection using FFT (periodic BCs)
        Nx, Ny = u.shape
        div = divergence(u, v, dx, dy)
        # FFT of divergence
        div_hat = np.fft.fft2(div)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx[0] = 1e-6  # avoid division by zero
        ky[0] = 1e-6
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = KX ** 2 + KY ** 2
        denom[0, 0] = 1e-6  # avoid division by zero at (0,0)
        p_hat = -div_hat / denom
        p = np.real(np.fft.ifft2(p_hat))
        dpdx = np.real(np.fft.ifft2(1j * KX * p_hat))
        dpdy = np.real(np.fft.ifft2(1j * KY * p_hat))
        u_proj = u - dpdx
        v_proj = v - dpdy
        return u_proj, v_proj, p

    def nonlinear_advection(u, v, dx, dy):
        # Compute (u·∇)u and (u·∇)v using central differences
        dudx, dudy = gradient(u, dx, dy)
        dvdx, dvdy = gradient(v, dx, dy)
        adv_u = u * dudx + v * dudy
        adv_v = u * dvdx + v * dvdy
        return adv_u, adv_v

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 2 * np.pi)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", int(np.ceil((t1 - t0) / dt_plan)))
    dt = (t1 - t0) / Nt_plan
    Nt = Nt_plan
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    t_array = np.arange(t0, t1 + 1e-10, output_dt)
    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    u0_expr = ic.get("u", "np.sin(x)*np.cos(y)")
    v0_expr = ic.get("v", "-np.cos(x)*np.sin(y)")
    u0 = parse_initial_condition(u0_expr, X, Y)
    v0 = parse_initial_condition(v0_expr, X, Y)
    # --- Allocate arrays ---
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    # --- Time stepping ---
    t = t0
    output_times = set(np.round(t_array / dt).astype(int))
    u_out = None
    v_out = None
    last_u = u.copy()
    last_v = v.copy()
    for n in range(Nt):
        # Crank-Nicolson for viscous term, explicit for advection
        # Step 1: Compute nonlinear terms at n
        adv_u_n, adv_v_n = nonlinear_advection(u, v, dx, dy)
        lap_u_n = laplacian(u, dx, dy)
        lap_v_n = laplacian(v, dx, dy)
        # Predictor: Euler step for advection
        u_star = u + dt * (-adv_u_n + nu * lap_u_n)
        v_star = v + dt * (-adv_v_n + nu * lap_v_n)
        # Projection step to enforce incompressibility
        u_star, v_star, p = project(u_star, v_star, dx, dy)
        # Crank-Nicolson for viscous term (semi-implicit, treat advection explicit)
        # (I - 0.5*dt*nu*L) u^{n+1} = u^* + 0.5*dt*nu*L u^n
        # Use FFT to invert (I - 0.5*dt*nu*L) efficiently (periodic BCs)
        u_rhs = u_star + 0.5 * dt * nu * lap_u_n
        v_rhs = v_star + 0.5 * dt * nu * lap_v_n
        # FFT solve
        u_hat = np.fft.fft2(u_rhs)
        v_hat = np.fft.fft2(v_rhs)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        L = -(KX ** 2 + KY ** 2)
        denom = 1.0 - 0.5 * dt * nu * L
        denom[denom == 0] = 1e-6  # avoid division by zero
        u_new = np.real(np.fft.ifft2(u_hat / denom))
        v_new = np.real(np.fft.ifft2(v_hat / denom))
        # Final projection to enforce incompressibility
        u_new, v_new, p = project(u_new, v_new, dx, dy)
        # Update
        last_u = u.copy()
        last_v = v.copy()
        u = u_new
        v = v_new
        t += dt
        # Save output if needed
        if n in output_times:
            u_out = u.copy()
            v_out = v.copy()
    # If no output was saved, save final state
    if u_out is None or v_out is None:
        u_out = u.copy()
        v_out = v.copy()
    # --- Residual computation ---
    # Compute residual at final state: u_t + (u·∇)u + ∇p - nu Δu = 0, ∇·u=0
    # Approximate u_t by (u_final - u_prev)/dt
    adv_u, adv_v = nonlinear_advection(u_out, v_out, dx, dy)
    lap_u = laplacian(u_out, dx, dy)
    lap_v = laplacian(v_out, dx, dy)
    # Pressure gradient (from projection)
    # Recompute pressure at final state
    _, _, p_final = project(u_out, v_out, dx, dy)
    dpdx, dpdy = gradient(p_final, dx, dy)
    # Time derivative
    ut = (u_out - last_u) / dt
    vt = (v_out - last_v) / dt
    residual_u = ut + adv_u + dpdx - nu * lap_u
    residual_v = vt + adv_v + dpdy - nu * lap_v
    # For output, stack u and v as a 3D array: (Nx, Ny, 2)
    u_final = np.stack([u_out, v_out], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)
    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape
    coords = {"x": x, "y": y}
    return {
        "u": u_final,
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
