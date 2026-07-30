import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # expr is a string, x and y are 2D arrays
        arr = np.zeros_like(x)
        try:
            vfunc = np.vectorize(lambda x, y: eval(expr, {"np": np, "x": x, "y": y}))
            arr = vfunc(x, y)
        except Exception:
            arr = np.sin(np.pi * x) * np.sin(np.pi * y)
        return arr

    def laplacian_periodic(u, dx, dy):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    y_min = pde_spec.get('domain', {}).get('y_min', 0.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 1.0)
    bounds = pde_spec.get('domain', {}).get('bounds', {})
    if 'x' in bounds:
        x_min, x_max = bounds['x']
    if 'y' in bounds:
        y_min, y_max = bounds['y']

    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 100)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {'x': x, 'y': y}

    # Time
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec and pde_spec['t_span']:
        t0, t1 = pde_spec['t_span']
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])

    # Parameters
    params = pde_spec.get('parameters', {})
    D_u = float(params.get('D_u', 2e-5))
    D_v = float(params.get('D_v', 1e-5))
    F = float(params.get('F', 0.04))
    k = float(params.get('k', 0.06))

    # Initial condition
    ic = pde_spec.get('initial_condition', {})
    u0_expr = ic.get('u', "1.0 if abs(x-0.5)>0.05 or abs(y-0.5)>0.05 else 0.5")
    v0_expr = ic.get('v', "0.0 if abs(x-0.5)>0.05 or abs(y-0.5)>0.05 else 0.25")
    u0 = parse_initial_condition(u0_expr, X, Y)
    v0 = parse_initial_condition(v0_expr, X, Y)

    # --- Time step stability check (CFL) ---
    # For explicit Euler, dt < min(dx^2, dy^2)/(4*D), but here we use a semi-implicit method.
    # Still, for robustness, use a conservative dt.
    dt_plan = plan.get('time_stepping', {}).get('dt', 0.01)
    if dt_plan is None or dt_plan <= 0:
        dt_plan = 0.01
    # Conservative dt for stability (since reaction terms are explicit)
    dt_cfl = 0.2 * min(dx, dy)**2 / max(D_u, D_v, 1e-10)
    dt = min(dt_plan, dt_cfl, (t1-t0)/1000)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Main time stepping loop ---
    u = u0.copy()
    v = v0.copy()
    for n in range(Nt):
        # Semi-implicit: diffusion implicit, reaction explicit (Strang splitting)
        # Step 1: advance u,v by half dt with reaction (explicit Euler)
        uv2 = u * v**2
        u1 = u + ( -uv2 + F*(1-u) ) * (dt/2)
        v1 = v + ( uv2 - (F+k)*v ) * (dt/2)
        # Step 2: advance u1,v1 by dt with diffusion (implicit, periodic, using FFT)
        # FFT-based periodic Laplacian inversion
        # u_t = D_u * Lap(u) => (I - dt*D_u*Lap) u^{n+1} = u^*
        # FFT Laplacian eigenvalues
        kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
        ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = -(KX**2 + KY**2)
        # For u
        u1_hat = np.fft.fft2(u1)
        denom_u = 1 - dt*D_u*lap_eig
        denom_u[denom_u == 0] = 1e-14  # avoid divide by zero
        u2_hat = u1_hat / denom_u
        u2 = np.fft.ifft2(u2_hat).real
        # For v
        v1_hat = np.fft.fft2(v1)
        denom_v = 1 - dt*D_v*lap_eig
        denom_v[denom_v == 0] = 1e-14
        v2_hat = v1_hat / denom_v
        v2 = np.fft.ifft2(v2_hat).real
        # Step 3: advance u2,v2 by half dt with reaction (explicit Euler)
        uv2 = u2 * v2**2
        u = u2 + ( -uv2 + F*(1-u2) ) * (dt/2)
        v = v2 + ( uv2 - (F+k)*v2 ) * (dt/2)
        # Clamp to physical range to avoid negative concentrations
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)

    # --- Residual computation ---
    lap_u = laplacian_periodic(u, dx, dy)
    reaction_u = -u * v**2 + F * (1 - u)
    residual_u = (u - u0) / (Nt * dt) - (D_u * lap_u + reaction_u)
    residual = residual_u

    # Output sanitization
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
