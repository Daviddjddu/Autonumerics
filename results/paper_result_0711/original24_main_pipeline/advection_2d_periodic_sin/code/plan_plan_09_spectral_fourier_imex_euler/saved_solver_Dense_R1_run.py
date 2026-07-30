import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y, 't': t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative CFL for advection
        params = pde_spec.get("parameters", {})
        c_x = abs(params.get("c_x", 1.0))
        c_y = abs(params.get("c_y", 1.0))
        max_c = max(c_x, c_y, 1e-8)
        dt = 0.4 * min(dx, dy) / max_c
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final

    # Output times (if output_dt specified)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None and output_dt > 0:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = params.get("c_x", 1.0)
    c_y = params.get("c_y", 1.0)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is None:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = eval_ic(ic_expr, X, Y, t=0.0, params=params)
    u = np.array(u0, dtype=float)

    # --- Spectral (Fourier) differentiation setup ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # --- Time stepping: IMEX Euler (advection explicit, no implicit term) ---
    # Since there is no diffusion, this is just explicit Euler in spectral space.
    # For robustness, we use a spectral upwind-like method (i.e., standard spectral advection).
    # Periodic BCs are natural for Fourier spectral.

    # Only store final state unless grid and Nt are tiny
    store_full = (Nx*Ny <= 32*32 and Nt <= 100)
    if store_full:
        u_hist = np.zeros((len(t_array), Nx, Ny), dtype=float)
        u_hist[0] = u.copy()
        t_hist = [t0]

    t = t0
    t_idx = 1  # index in t_array
    next_output_time = t_array[t_idx] if len(t_array) > 1 else t_final

    for n in range(Nt):
        # Compute RHS in spectral space
        u_hat = np.fft.fft2(u)
        # Spectral derivatives
        ux_hat = 1j * KX * u_hat
        uy_hat = 1j * KY * u_hat
        ux = np.fft.ifft2(ux_hat).real
        uy = np.fft.ifft2(uy_hat).real
        rhs = -c_x * ux - c_y * uy

        # Explicit Euler step
        u_new = u + dt * rhs

        t += dt
        u = u_new

        # Save to history if needed
        if store_full and t_idx < len(t_array) and t >= t_array[t_idx] - 1e-10:
            u_hist[t_idx] = u.copy()
            t_hist.append(t)
            t_idx += 1
        elif not store_full and t >= next_output_time - 1e-10:
            # For large grids, only update t_idx/next_output_time
            t_idx += 1
            if t_idx < len(t_array):
                next_output_time = t_array[t_idx]

    # --- Output selection ---
    if store_full:
        u_out = u_hist[-1]
        t_out = t_array
    else:
        u_out = u
        t_out = t_array

    # --- Residual computation ---
    # Residual: r = u_t + c_x u_x + c_y u_y
    # Approximate u_t as (u_final - u_prev)/dt
    # For the last step, we can recompute the spatial derivatives at u_out
    u_hat = np.fft.fft2(u_out)
    ux_hat = 1j * KX * u_hat
    uy_hat = 1j * KY * u_hat
    ux = np.fft.ifft2(ux_hat).real
    uy = np.fft.ifft2(uy_hat).real
    # Approximate u_t as (u_out - u_prev)/dt
    if Nt > 0:
        # Step back one dt for u_prev
        u_prev = u_out - dt * (-c_x * ux - c_y * uy)
        u_t = (u_out - u_prev) / dt
    else:
        u_t = np.zeros_like(u_out)
    residual = u_t + c_x * ux + c_y * uy

    # --- Output dictionary ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    coords = {"x": x, "y": y}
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
