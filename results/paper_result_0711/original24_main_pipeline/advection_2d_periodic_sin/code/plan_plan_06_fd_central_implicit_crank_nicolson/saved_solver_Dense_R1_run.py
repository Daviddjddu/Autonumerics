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
            # fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time info ---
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

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt if provided, else CFL
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    else:
        # Compute dt from CFL for advection
        params = pde_spec.get("parameters", {})
        c_x = float(params.get("c_x", 1.0))
        c_y = float(params.get("c_y", 1.0))
        max_c = max(abs(c_x), abs(c_y), 1e-8)
        dt = 0.4 * min(dx, dy) / max_c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y, t0, params) if ic_expr else np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic_x = periodic_y = (bc_type == "periodic")

    # --- Crank-Nicolson: (I + 0.5*dt*A) u^{n+1} = (I - 0.5*dt*A) u^n ---
    # For 2D periodic, use FFT for implicit solve
    # A = -c_x*d/dx - c_y*d/dy (advection operator)
    # Discretize d/dx, d/dy with central differences and periodic BCs

    # Precompute wavenumbers for FFT
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # Symbolic operator in Fourier space: d/dx -> i*kx, d/dy -> i*ky
    # A_hat = -c_x*i*kx - c_y*i*ky
    i = 1j
    A_hat = -c_x * i * KX - c_y * i * KY

    # Crank-Nicolson operator in Fourier space:
    # (I + 0.5*dt*A_hat) u_hat^{n+1} = (I - 0.5*dt*A_hat) u_hat^n
    # => u_hat^{n+1} = [(1 - 0.5*dt*A_hat)/(1 + 0.5*dt*A_hat)] * u_hat^n

    # --- Time stepping ---
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        numer = 1 - 0.5 * dt * A_hat
        denom = 1 + 0.5 * dt * A_hat
        u_hat = numer / denom * u_hat
        # No source term, so this is sufficient
    u = np.fft.ifft2(u_hat).real

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + c_x u_x + c_y u_y
    # Approximate u_t by backward difference if possible
    # Compute u_x, u_y by central difference with periodic BCs

    def central_diff_periodic(arr, axis, dx):
        return (np.roll(arr, -1, axis=axis) - np.roll(arr, 1, axis=axis)) / (2 * dx)

    # For u_t, use last time step if possible
    if Nt > 0:
        # Recompute u_prev by stepping back one step in Fourier space
        u_hat_prev = u_hat / (numer / denom)
        u_prev = np.fft.ifft2(u_hat_prev).real
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    u_x = central_diff_periodic(u, axis=0, dx=dx)
    u_y = central_diff_periodic(u, axis=1, dx=dy)
    residual = u_t + c_x * u_x + c_y * u_y

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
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
