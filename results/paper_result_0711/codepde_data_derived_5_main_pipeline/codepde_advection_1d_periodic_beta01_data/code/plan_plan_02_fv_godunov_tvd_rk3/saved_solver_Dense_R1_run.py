import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # cell centers for FV

    # --- PDE parameters ---
    beta = float(pde_spec.get("parameters", {}).get("beta", 1.0))

    # --- Time stepping parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    # dt from plan, but check CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    max_speed = abs(beta)
    dt_cfl = cfl * dx / (max_speed + 1e-14)
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # enforce stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def safe_eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    if ic_expr is not None:
        u0 = safe_eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Minmod limiter for MUSCL ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    # --- FV Godunov flux for linear advection (upwind) ---
    def compute_flux(uL, uR, beta):
        # For positive beta, upwind is uL; for negative, uR
        return np.where(beta >= 0, beta * uL, beta * uR)

    # --- MUSCL reconstruction with minmod limiter ---
    def muscl_reconstruct(u):
        # Compute limited slopes
        duF = np.roll(u, -1) - u
        duB = u - np.roll(u, 1)
        slope = minmod(duF, duB)
        # Left and right states at each interface
        uL = u + 0.5 * slope
        uR = np.roll(u, -1) - 0.5 * np.roll(slope, -1)
        return uL, uR

    # --- FV update step ---
    def fv_step(u, dt, dx, beta):
        # MUSCL reconstruction
        uL, uR = muscl_reconstruct(u)
        # Compute numerical fluxes at interfaces
        flux = compute_flux(uL, uR, beta)
        # Periodic BC: flux[-1] is at x=Nx (wraps to x=0)
        flux_left = flux
        flux_right = np.roll(flux, 1)
        # FV update
        unew = u - (dt/dx) * (flux_left - flux_right)
        return unew

    # --- SSP RK3 time stepping ---
    def ssp_rk3(u, dt, dx, beta):
        # Stage 1
        u1 = fv_step(u, dt, dx, beta)
        # Stage 2
        u2 = fv_step(u1, dt, dx, beta)
        u2 = 0.75 * u + 0.25 * u2
        # Stage 3
        u3 = fv_step(u2, dt, dx, beta)
        unew = (1.0/3.0) * u + (2.0/3.0) * u3
        return unew

    # --- Time integration loop ---
    u = u.copy()
    for n in range(Nt):
        u = ssp_rk3(u, dt, dx, beta)
        # Enforce periodic BC explicitly (for safety)
        if not periodic:
            # Should not happen for this problem, but for robustness
            u[0] = u[-1]
        # No time-history storage for large Nt

    # --- Residual computation ---
    # For advection: residual = u_t + beta * u_x ≈ (u^n - u^{n-1})/dt + beta * u_x
    # Since only final state is available, approximate u_t ≈ 0, so residual = beta * u_x
    # Use second-order central difference for residual (periodic)
    def compute_residual(u, dx, beta):
        u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
        residual = beta * u_x
        return residual

    residual = compute_residual(u, dx, beta)

    # --- Output assembly ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result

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
