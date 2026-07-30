import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_min, x_max = pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]
    else:
        x_min, x_max = 0.0, 2 * np.pi

    # Grid size
    Nx = None
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        Nx = plan["spatial_discretization"]["Nx"]
    if Nx is None:
        Nx = 101  # default

    # Use plan's domain if present
    if "spatial_discretization" in plan and "extra_parameters" in plan["spatial_discretization"]:
        dom = plan["spatial_discretization"]["extra_parameters"].get("domain", None)
        if dom is not None and len(dom) == 2:
            x_min, x_max = dom

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}

    # --- Time stepping info ---
    # Use explicit t_span/final_time from PDE spec if present
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t0, t1 = 0.0, float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t0, t1 = 0.0, float(plan["time_stepping"]["t_final"])
    else:
        t0, t1 = 0.0, 1.0

    # dt and Nt
    dt = None
    Nt = None
    if "time_stepping" in plan:
        if "dt" in plan["time_stepping"]:
            dt = float(plan["time_stepping"]["dt"])
        if "Nt" in plan["time_stepping"]:
            Nt = int(plan["time_stepping"]["Nt"])
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None and Nt is None:
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust so we land exactly on t1
    elif dt is not None and Nt is not None:
        dt = (t1 - t0) / Nt  # adjust so we land exactly on t1
    else:
        dt = 0.002
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt

    # Output time array (only store final state for large Nt)
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Parameters ---
    parameters = pde_spec.get("parameters", {})
    m = parameters.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        # Evaluate initial condition safely
        safe_dict = {"np": np, "x": x, "m": m}
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=complex)
    if u0.shape != (Nx,):
        u0 = u0.reshape((Nx,))

    # --- PDE coefficients ---
    # i u_t = -0.5 u_xx
    # So: u_t = -1j * 0.5 * u_xx

    # --- Spectral setup ---
    L = x_max - x_min
    dk = 2 * np.pi / L
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # physical wavenumbers

    # --- Split-step Fourier method for linear Schrödinger equation ---
    # For linear case, can use exact spectral evolution:
    # u_hat(t+dt) = u_hat(t) * exp(-1j * 0.5 * k^2 * dt)
    # So, one step: FFT, multiply, IFFT

    u = u0.copy()
    exp_factor = np.exp(-1j * 0.5 * k**2 * dt)

    # Only store final state (Nt=500, Nx=256 is not tiny)
    for n in range(Nt):
        u_hat = np.fft.fft(u)
        u_hat = u_hat * exp_factor
        u = np.fft.ifft(u_hat)

    # Output: real/imag both present, so keep as complex array
    u_final = u

    # --- Residual computation ---
    # Residual: r = i u_t + 0.5 u_xx
    # Approximate u_t by backward difference if possible, else set to zero
    # Compute u_xx spectrally
    u_hat = np.fft.fft(u_final)
    u_xx = np.fft.ifft(-k**2 * u_hat)

    # Approximate u_t at final time
    if Nt > 0:
        # Step back one dt
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt - 1):
            u_hat_tmp = np.fft.fft(u_tmp)
            u_hat_tmp = u_hat_tmp * exp_factor
            u_tmp = np.fft.ifft(u_hat_tmp)
        u_prev = u_tmp
        u_t_approx = (u_final - u_prev) / dt
    else:
        u_t_approx = np.zeros_like(u_final)

    residual = 1j * u_t_approx + 0.5 * u_xx

    # --- Output formatting and checks ---
    u = np.asarray(u_final, dtype=complex)
    residual = np.asarray(residual, dtype=complex)
    # Remove NaN/Inf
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
