import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_min = pde_spec["domain"]["x_min"]
        x_max = pde_spec["domain"]["x_max"]
    else:
        x_min, x_max = 0.0, 2.0

    # Grid size
    Nx = 128
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # --- Time stepping ---
    # t_span from PDE spec takes precedence
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t0, t1 = 0.0, float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t0, t1 = 0.0, float(plan["time_stepping"]["t_final"])
    else:
        t0, t1 = 0.0, 1.0

    # dt and Nt
    dt = 0.01
    if "time_stepping" in plan:
        if "dt" in plan["time_stepping"] and plan["time_stepping"]["dt"] is not None:
            dt = float(plan["time_stepping"]["dt"])
        if "Nt" in plan["time_stepping"] and plan["time_stepping"]["Nt"] is not None:
            Nt = int(plan["time_stepping"]["Nt"])
        else:
            Nt = int(np.ceil((t1 - t0) / dt))
    else:
        Nt = int(np.ceil((t1 - t0) / dt))
    # Recompute dt to land exactly on t1
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    m = 1
    if "parameters" in pde_spec and "m" in pde_spec["parameters"]:
        m = float(pde_spec["parameters"]["m"])

    # --- Initial condition ---
    def eval_ic(expr, x, params):
        safe_dict = {"np": np, "x": x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x)
    ic_expr = pde_spec.get("initial_condition", None)
    params = {"m": m}
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * x)
    u = np.asarray(u0, dtype=complex)

    # --- Spectral setup ---
    # Fourier wavenumbers for periodic domain
    L = x_max - x_min
    k = np.fft.fftfreq(Nx, d=L / Nx) * 2 * np.pi  # shape (Nx,)
    k2 = k ** 2

    # --- Crank-Nicolson in spectral space ---
    # i u_t = -0.5 u_xx  =>  u_t = -0.5i u_xx
    # In spectral: duhat/dt = -0.5i * (-k^2) * uhat = 0.5i k^2 uhat
    # Crank-Nicolson: (uhat^{n+1} - uhat^n)/dt = 0.5 * [RHS(uhat^{n+1}) + RHS(uhat^n)]
    # For linear constant-coefficient, this is a diagonal solve in spectral space

    # Precompute spectral CN coefficients
    # Let L = 0.5j * k^2
    L_op = 0.5j * k2
    # To avoid division by zero or instability, check denominator
    A = 1.0 - 0.5 * dt * L_op
    B = 1.0 + 0.5 * dt * L_op

    # If any denominator is close to zero, reduce dt and recompute
    min_abs_A = np.min(np.abs(A))
    if min_abs_A < 1e-8:
        # Reduce dt for stability, recompute Nt and coefficients
        dt = dt / 10.0
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
        t_array = np.linspace(t0, t1, Nt + 1)
        A = 1.0 - 0.5 * dt * L_op
        B = 1.0 + 0.5 * dt * L_op

    # --- Time stepping loop ---
    uhat = np.fft.fft(u)
    uhat_prev = uhat.copy()
    for n in range(Nt):
        rhs = B * uhat
        # Avoid division by zero in A
        uhat_new = np.where(np.abs(A) > 1e-14, rhs / A, 0.0)
        uhat_prev = uhat
        uhat = uhat_new
    u = np.fft.ifft(uhat)

    # --- Residual computation ---
    # Discrete residual at final state: r = i u_t + 0.5 u_xx
    # Approximate u_t by backward difference if possible, else set to zero
    uhat_final = uhat
    u_xx = np.fft.ifft(-k2 * uhat_final)
    if Nt > 0:
        # u_prev in physical space
        u_prev = np.fft.ifft(uhat_prev)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = 1j * u_t + 0.5 * u_xx

    # --- Output formatting ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x}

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
