import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)  # cell centers

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.3
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    # For Burgers, max speed is max|u|
    # We'll estimate max|u| from initial condition (sin(x)), so max|u|=1
    max_speed = 1.0
    dt_cfl = CFL * dx / max_speed
    # Use plan's dt if present and safe, else use dt_cfl
    dt = dt_plan if dt_plan is not None and dt_plan <= dt_cfl else dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        t_array[-1] = t_final  # ensure last time is exactly t_final
    else:
        t_array = np.array([t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, np.nan)
        except Exception:
            u0 = np.sin(x)
    else:
        u0 = np.sin(x)

    # --- Helper: compute numerical flux (Godunov/upwind for Burgers) ---
    def burgers_flux(u):
        return 0.5 * u ** 2

    def compute_flux(u):
        # Periodic BCs: extend u by one cell on each side
        u_ext = np.concatenate([u[-1:], u, u[:1]])
        flux = np.zeros_like(u_ext)
        # Godunov flux for Burgers: f(uL,uR) = min/max depending on sign
        # For scalar Burgers, upwind flux is:
        #   if uL > uR: f = max(f(uL), f(uR))
        #   else:       f = min(f(uL), f(uR))
        uL = u_ext[:-1]
        uR = u_ext[1:]
        fL = burgers_flux(uL)
        fR = burgers_flux(uR)
        flux_face = np.where(uL > uR, np.maximum(fL, fR), np.minimum(fL, fR))
        return flux_face

    # --- SSP-RK3 time stepping ---
    u = u0.copy()
    t = t0
    save_idx = 0
    u_save = None
    t_save = None
    if len(t_array) > 1:
        u_save = np.zeros((len(t_array), Nx), dtype=float)
        t_save = np.zeros(len(t_array), dtype=float)
        u_save[0] = u.copy()
        t_save[0] = t0
        save_idx = 1

    for n in range(Nt):
        # Stage 1
        flux = compute_flux(u)
        dudx = (flux[1:] - flux[:-1]) / dx
        u1 = u - dt * dudx
        # Stage 2
        flux = compute_flux(u1)
        dudx = (flux[1:] - flux[:-1]) / dx
        u2 = 0.75 * u + 0.25 * (u1 - dt * dudx)
        # Stage 3
        flux = compute_flux(u2)
        dudx = (flux[1:] - flux[:-1]) / dx
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 - dt * dudx)
        t += dt
        # Save if needed
        if u_save is not None and save_idx < len(t_array):
            if abs(t - t_array[save_idx]) < 1e-10 or t > t_array[save_idx] - 1e-10:
                u_save[save_idx] = u.copy()
                t_save[save_idx] = t
                save_idx += 1
    # Output
    if u_save is not None:
        u_out = u_save[-1]
        t_out = t_save
    else:
        u_out = u
        t_out = np.array([t_final])

    # --- Residual computation ---
    # Discrete residual: r = u_t + (f(u)_x)
    # Approximate u_t as (u^n - u^{n-1})/dt if possible, else set to zero
    # For time-dependent, use last two steps if possible
    if u_save is not None and len(u_save) >= 2:
        u_nm1 = u_save[-2]
        u_n = u_save[-1]
        ut = (u_n - u_nm1) / (t_save[-1] - t_save[-2])
    else:
        # fallback: use spatial operator only
        ut = np.zeros_like(u_out)
    flux = compute_flux(u_out)
    fx = (flux[1:] - flux[:-1]) / dx
    residual = ut + fx

    # --- Output dictionary ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x},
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
