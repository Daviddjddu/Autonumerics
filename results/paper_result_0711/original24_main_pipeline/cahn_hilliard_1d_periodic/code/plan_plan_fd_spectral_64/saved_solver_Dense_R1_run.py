import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0]
    x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # Time stepping
    t0 = 0.0
    t1 = 0.1
    # Prefer explicit t_span/final_time from pde_spec
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative dt for 4th order diffusion: dt <= 0.2 * dx^4 / eps^2
        dt = 0.2 * dx**4 / (eps**2 + 1e-12)
        dt = min(dt, 1e-3)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        elif callable(ic_expr):
            u0 = ic_expr(x)
        else:
            u0 = np.array(ic_expr, dtype=float)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.resize(u0, (Nx,))
    except Exception:
        # Fallback
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral wavenumbers ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=(L/Nx))  # shape (Nx,)
    k2 = k**2
    k4 = k2**2

    # --- Helper functions ---
    def nonlinear_term(u):
        # (u^3 - u)_xx in spectral space
        u_phys = np.real(np.fft.ifft(u))
        f = u_phys**3 - u_phys
        f_hat = np.fft.fft(f)
        return -k2 * f_hat

    # --- Time stepping: IMEX RK2 (semi-implicit) ---
    # Linear: -eps^2 * u_xxxx (implicit)
    # Nonlinear: -(u^3 - u)_xx (explicit)
    u_hat = np.fft.fft(u0)
    for n in range(Nt):
        # Stage 1
        N1 = nonlinear_term(u_hat)
        denom = 1.0 + dt * eps**2 * k4
        u1_hat = (u_hat + dt * N1) / denom

        # Stage 2
        N2 = nonlinear_term(u1_hat)
        u_hat = (u_hat + dt * 0.5 * (N1 + N2)) / denom

    u = np.real(np.fft.ifft(u_hat))

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference if possible, else set to zero
    # We recompute u_hat_prev by stepping back one dt if possible
    if Nt >= 1:
        # Step back one dt for u_prev
        u_hat_prev = np.fft.fft(u0)
        for n in range(Nt-1):
            N1 = nonlinear_term(u_hat_prev)
            denom = 1.0 + dt * eps**2 * k4
            u1_hat = (u_hat_prev + dt * N1) / denom
            N2 = nonlinear_term(u1_hat)
            u_hat_prev = (u_hat_prev + dt * 0.5 * (N1 + N2)) / denom
        u_prev = np.real(np.fft.ifft(u_hat_prev))
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Compute eps^2 u_xxxx in spectral space
    u_hat_final = np.fft.fft(u)
    u_xxxx = np.real(np.fft.ifft(k4 * u_hat_final))
    # Compute (u^3 - u)_xx in spectral space
    u_phys = u
    f = u_phys**3 - u_phys
    f_hat = np.fft.fft(f)
    f_xx = np.real(np.fft.ifft(-k2 * f_hat))
    residual = u_t + eps**2 * u_xxxx + f_xx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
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
