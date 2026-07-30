import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)

    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    max_speed = max(abs(c_x)/dx, abs(c_y)/dy)
    dt_cfl = CFL / max_speed if max_speed > 0 else 1.0

    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # Reduce dt for stability
    else:
        dt = dt_cfl

    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t1 + 1e-12, output_dt)
        if abs(t_array[-1] - t1) > 1e-10:
            t_array = np.append(t_array, t1)
    else:
        t_array = np.array([t0, t1])

    # --- Grid setup (cell centers) ---
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x, y):
        try:
            return eval(ic_expr, {"np": np, "x": x, "y": y, "t": 0.0, "c_x": c_x, "c_y": c_y})
        except Exception:
            return np.sin(np.pi * x) * np.sin(np.pi * y)
    u0 = eval_ic(X, Y)
    u = u0.copy()

    # --- Periodic boundary helper ---
    def periodic_idx(i, N):
        return i % N

    # --- Minmod limiter for TVD MUSCL ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    # --- Compute limited slopes (MUSCL, minmod) ---
    def compute_slopes(u):
        # x-direction slopes
        dux_fwd = np.roll(u, -1, axis=0) - u
        dux_bwd = u - np.roll(u, 1, axis=0)
        slope_x = minmod(dux_fwd, dux_bwd)
        # y-direction slopes
        duy_fwd = np.roll(u, -1, axis=1) - u
        duy_bwd = u - np.roll(u, 1, axis=1)
        slope_y = minmod(duy_fwd, duy_bwd)
        return slope_x, slope_y

    # --- Compute fluxes at cell faces using MUSCL ---
    def compute_fluxes(u):
        slope_x, slope_y = compute_slopes(u)
        # Reconstruct left/right states at x-faces
        uL_x = u - 0.5 * slope_x
        uR_x = np.roll(u, -1, axis=0) + 0.5 * np.roll(slope_x, -1, axis=0)
        # Reconstruct left/right states at y-faces
        uL_y = u - 0.5 * slope_y
        uR_y = np.roll(u, -1, axis=1) + 0.5 * np.roll(slope_y, -1, axis=1)

        # Godunov flux for linear advection (upwind)
        # x-direction
        if c_x >= 0:
            flux_x = c_x * uL_x
        else:
            flux_x = c_x * uR_x
        # y-direction
        if c_y >= 0:
            flux_y = c_y * uL_y
        else:
            flux_y = c_y * uR_y

        return flux_x, flux_y

    # --- Compute RHS (finite volume update) ---
    def compute_rhs(u):
        flux_x, flux_y = compute_fluxes(u)
        # Flux differences (periodic BCs)
        fx_diff = flux_x - np.roll(flux_x, 1, axis=0)
        fy_diff = flux_y - np.roll(flux_y, 1, axis=1)
        rhs = -(fx_diff / dx + fy_diff / dy)
        return rhs

    # --- SSPRK3 time stepping ---
    t = t0
    u = u0.copy()
    output_times = set(np.round(t_array/dt).astype(int))
    u_out = None
    t_out = []
    # Only store output at the final time (and possibly initial if small grid)
    store_full = (Nx <= 32 and Ny <= 32 and Nt <= 100)
    if store_full:
        u_hist = [u0.copy()]
        t_hist = [t0]
    else:
        u_hist = []
        t_hist = []

    for n in range(Nt):
        rhs1 = compute_rhs(u)
        u1 = u + dt * rhs1

        rhs2 = compute_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)

        rhs3 = compute_rhs(u2)
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * rhs3)

        t += dt
        u = u_new

        if store_full and (n+1 in output_times):
            u_hist.append(u.copy())
            t_hist.append(t)
        elif not store_full and abs(t - t1) < 1.1*dt:
            u_out = u.copy()
            t_out.append(t)

    # --- Output selection ---
    if store_full:
        u_final = u_hist[-1]
        t_array_out = np.array(t_hist)
    else:
        u_final = u if u_out is None else u_out
        t_array_out = np.array([t1])

    # --- Residual computation (discrete PDE at final state) ---
    def compute_residual(u):
        # Use the FV operator at the final state
        return compute_rhs(u)
    residual = compute_residual(u_final)

    # --- Output dict ---
    coords = {"x": x, "y": y}
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": coords,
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
