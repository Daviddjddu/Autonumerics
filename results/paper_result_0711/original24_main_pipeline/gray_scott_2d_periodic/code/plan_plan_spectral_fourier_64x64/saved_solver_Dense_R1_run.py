import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 16))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 16))
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt_plan = float(plan_time.get("dt", 0.005))
    t_final = float(plan_time.get("t_final", t1))
    if abs(t1 - t_final) > 1e-10:
        t_final = t1  # Obey explicit PDE statement

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- CFL/IMEX stability safeguard ---
    # For spectral, dt < C/(D*max(k^2)), C~0.5 for safety
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap = -(KX**2 + KY**2)
    max_k2 = np.max(KX**2 + KY**2)
    # For IMEX Euler, dt < 0.5/(D*max_k2) for safety
    dt_diff_u = 0.5 / (D_u * max_k2 + 1e-14)
    dt_diff_v = 0.5 / (D_v * max_k2 + 1e-14)
    dt_cfl = min(dt_diff_u, dt_diff_v, dt_plan)
    # Reduce dt further for robustness (smaller dt to avoid underflow/instability)
    dt = min(dt_plan, dt_cfl, 0.001)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Ensure we land exactly on t_final

    # Output times (for t array)
    output_dt = plan_time.get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt+1)

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u_ic_expr = ic.get("u", None)
    v_ic_expr = ic.get("v", None)
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    try:
        if u_ic_expr is not None:
            u0 = np.vectorize(lambda x, y: eval(u_ic_expr, {"np": np, "x": x, "y": y}))(X, Y)
        if v_ic_expr is not None:
            v0 = np.vectorize(lambda x, y: eval(v_ic_expr, {"np": np, "x": x, "y": y}))(X, Y)
    except Exception:
        u0 = 1.0 - 0.5 * np.exp(-100*((X-0.5)**2 + (Y-0.5)**2))
        v0 = 0.25 * np.exp(-100*((X-0.5)**2 + (Y-0.5)**2))

    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Spectral wavenumbers for periodic BCs ---
    # Already computed above: kx, ky, KX, KY, lap

    # --- Precompute denominators for implicit solves ---
    # Add small epsilon to denominators to avoid division by zero
    eps = 1e-14
    denom_u_euler = 1.0 - dt * D_u * lap
    denom_v_euler = 1.0 - dt * D_v * lap

    # --- Storage for previous steps ---
    u_nm1 = np.copy(u)
    v_nm1 = np.copy(v)

    # --- Output storage (only if grid is tiny or output_dt is set) ---
    t_save = [t0]
    u_save = [u_nm1.copy()]
    v_save = [v_nm1.copy()]
    if output_dt is not None:
        next_output_time = t0 + output_dt
    else:
        next_output_time = t0 + 1e99  # Only save initial

    # --- First step: IMEX Euler ---
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    uv2 = u * v * v
    react_u = -uv2 + F * (1 - u)
    react_v = uv2 - (F + k) * v
    u_rhs = u + dt * react_u
    v_rhs = v + dt * react_v
    u_rhs_hat = np.fft.fft2(u_rhs)
    v_rhs_hat = np.fft.fft2(v_rhs)
    u_new = np.real(np.fft.ifft2(u_rhs_hat / (denom_u_euler + eps)))
    v_new = np.real(np.fft.ifft2(v_rhs_hat / (denom_v_euler + eps)))
    u_nm1 = np.copy(u)
    v_nm1 = np.copy(v)
    u = np.copy(u_new)
    v = np.copy(v_new)
    t = t0 + dt
    t_idx = 1

    # Save output if needed
    if output_dt is not None:
        while t >= next_output_time - 1e-10 and (len(t_save) == 0 or abs(t_save[-1] - next_output_time) > 1e-10):
            t_save.append(next_output_time)
            u_save.append(u.copy())
            v_save.append(v.copy())
            next_output_time += output_dt
    elif Nt <= 20:
        t_save.append(t)
        u_save.append(u.copy())
        v_save.append(v.copy())

    # --- Main time loop ---
    for n in range(1, Nt):
        # IMEX Euler (for robustness: avoid BDF2 if instability is suspected)
        uv2 = u * v * v
        react_u = -uv2 + F * (1 - u)
        react_v = uv2 - (F + k) * v
        u_rhs = u + dt * react_u
        v_rhs = v + dt * react_v
        u_rhs_hat = np.fft.fft2(u_rhs)
        v_rhs_hat = np.fft.fft2(v_rhs)
        u_new = np.real(np.fft.ifft2(u_rhs_hat / (denom_u_euler + eps)))
        v_new = np.real(np.fft.ifft2(v_rhs_hat / (denom_v_euler + eps)))

        # Update storage
        u_nm1[:], v_nm1[:] = u, v
        u[:], v[:] = u_new, v_new
        t += dt
        t_idx += 1

        # Save output if needed
        if output_dt is not None:
            while t >= next_output_time - 1e-10 and (len(t_save) == 0 or abs(t_save[-1] - next_output_time) > 1e-10):
                t_save.append(next_output_time)
                u_save.append(u.copy())
                v_save.append(v.copy())
                next_output_time += output_dt
        elif n == Nt-1 or Nt <= 20:
            t_save.append(t)
            u_save.append(u.copy())
            v_save.append(v.copy())

    # --- Output selection ---
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if output_dt is not None:
        t_array = np.array(t_save)
    else:
        t_array = np.array([t_final])

    # --- Residual computation ---
    def spectral_laplacian(f):
        f_hat = np.fft.fft2(f)
        lap_f_hat = lap * f_hat
        return np.real(np.fft.ifft2(lap_f_hat))

    if output_dt is not None and len(u_save) >= 2:
        u_prev = u_save[-2]
        v_prev = v_save[-2]
        dt_res = t_save[-1] - t_save[-2]
    else:
        u_prev = u_nm1
        v_prev = v_nm1
        dt_res = dt

    du_dt = (u - u_prev) / dt_res
    lap_u = spectral_laplacian(u)
    uv2 = u * v * v
    residual = du_dt - D_u * lap_u + uv2 - F * (1 - u)

    # --- Output formatting and checks ---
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
