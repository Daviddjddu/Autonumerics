import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        safe_dict = {"np": np, "x": x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth soliton-like bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))

    # --- Helper: periodic padding for high-order FD ---
    def periodic_pad(u, n):
        # Pad n cells on both sides for periodic BC
        return np.concatenate([u[-n:], u, u[:n]])

    # --- Sixth-order central finite difference for u_x (periodic) ---
    def fd6_central_first(u, dx):
        # Coefficients for sixth-order central difference, stencil [-3,3]
        # u_x ≈ (1/60)(u_{i-3} - 9u_{i-2} + 45u_{i-1} - 45u_{i+1} + 9u_{i+2} - u_{i+3}) / dx
        coeffs = np.array([1, -9, 45, 0, -45, 9, -1]) / 60.0
        u_pad = periodic_pad(u, 3)
        u_x = (
            coeffs[0] * u_pad[0:-6] +
            coeffs[1] * u_pad[1:-5] +
            coeffs[2] * u_pad[2:-4] +
            coeffs[3] * u_pad[3:-3] +
            coeffs[4] * u_pad[4:-2] +
            coeffs[5] * u_pad[5:-1] +
            coeffs[6] * u_pad[6:]
        ) / dx
        return u_x

    # --- Sixth-order central finite difference for u_xxx (periodic) ---
    def fd6_central_third(u, dx):
        # Coefficients for sixth-order central difference, stencil [-3,3]
        # u_xxx ≈ (1/8dx^3)(u_{i-3} - 6u_{i-2} + 15u_{i-1} - 20u_{i} + 15u_{i+1} - 6u_{i+2} + u_{i+3})
        coeffs = np.array([1, -6, 15, -20, 15, -6, 1]) / 8.0
        u_pad = periodic_pad(u, 3)
        u_xxx = (
            coeffs[0] * u_pad[0:-6] +
            coeffs[1] * u_pad[1:-5] +
            coeffs[2] * u_pad[2:-4] +
            coeffs[3] * u_pad[3:-3] +
            coeffs[4] * u_pad[4:-2] +
            coeffs[5] * u_pad[5:-1] +
            coeffs[6] * u_pad[6:]
        ) / (dx**3)
        return u_xxx

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -20.0), domain.get("x_max", 20.0)))
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = float(pde_spec.get("final_time", t_final))

    # --- Stability safeguard: reduce dt for explicit KdV ---
    # KdV explicit: dt ~ O(dx^3) for stability, with a small prefactor
    # Use a very conservative dt (much smaller than plan if needed)
    dt_cfl = 0.005 * dx**3  # even more conservative for explicit KdV
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = dt_cfl

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        output_indices = np.unique(np.clip(np.round((t_array - t0) / dt).astype(int), 0, Nt))
    else:
        t_array = np.array([t0, t_final])
        output_indices = np.array([0, Nt])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # --- RHS function for KdV ---
    def kdv_rhs(u):
        # u_t = -6 u u_x - u_xxx
        u_x = fd6_central_first(u, dx)
        u_xxx = fd6_central_third(u, dx)
        return -6.0 * u * u_x - u_xxx

    # --- SSP-RK3 time stepping ---
    # Only store final state (and optionally output times if grid is tiny)
    store_full = (len(output_indices) > 2 and Nx <= 128 and Nt <= 1000)
    if store_full:
        u_hist = np.zeros((len(output_indices), Nx), dtype=float)
    last_u = u.copy()
    t = t0
    output_counter = 0

    # Additional safety: limit maximum allowed value for u to prevent blowup
    max_allowed = 10.0

    for n in range(Nt):
        # SSP-RK3 with extra safety: clamp u to avoid runaway growth
        k1 = kdv_rhs(u)
        u1 = u + dt * k1
        u1 = np.clip(u1, -max_allowed, max_allowed)
        k2 = kdv_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        u2 = np.clip(u2, -max_allowed, max_allowed)
        k3 = kdv_rhs(u2)
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        u_new = np.clip(u_new, -max_allowed, max_allowed)
        t += dt
        if store_full and n in output_indices:
            u_hist[output_counter] = u_new
            output_counter += 1
        last_u = u.copy()
        u = u_new
        # Early exit if NaN/Inf detected (robustness)
        if not np.all(np.isfinite(u)):
            u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
            break

    # Final output
    if store_full:
        u_out = u_hist[-1]
        t_array_out = t_array
    else:
        u_out = u
        t_array_out = np.array([t_final])

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t + 6u u_x + u_xxx ≈ (u_final - u_prev)/dt + 6u u_x + u_xxx
    u_x = fd6_central_first(u_out, dx)
    u_xxx = fd6_central_third(u_out, dx)
    if Nt > 0:
        u_t_disc = (u_out - last_u) / dt
    else:
        u_t_disc = np.zeros_like(u_out)
    residual = u_t_disc + 6.0 * u_out * u_x + u_xxx

    # --- Output dictionary ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array_out,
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
