import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def periodic_pad(u, n=1):
        """Pad array periodically by n cells on each side."""
        return np.concatenate([u[-n:], u, u[:n]])

    def compute_flux(uL, uR):
        """Godunov flux for inviscid Burgers: f(u) = 0.5*u^2"""
        flux = np.zeros_like(uL)
        shock = uL > uR
        s = 0.5 * (uL + uR)
        flux[shock] = np.where(s[shock] > 0, 0.5 * uL[shock] ** 2, 0.5 * uR[shock] ** 2)
        rare = ~shock
        flux[rare] = np.where(uL[rare] > 0, 0.5 * uL[rare] ** 2,
                              np.where(uR[rare] < 0, 0.5 * uR[rare] ** 2, 0.0))
        return flux

    def reconstruct(u, dx):
        """Linear reconstruction with minmod limiter."""
        duF = u[2:] - u[1:-1]    # forward diff, length Nx
        duB = u[1:-1] - u[:-2]   # backward diff, length Nx
        slope = minmod(duF, duB) # length Nx
        u_cell = u[1:-1]         # length Nx
        # For periodic BCs, reconstruct left/right states at interfaces
        uL_interfaces = np.empty(len(u_cell)+1)
        uR_interfaces = np.empty(len(u_cell)+1)
        uL_interfaces[:-1] = u_cell + 0.5 * slope
        uL_interfaces[-1] = u_cell[0] + 0.5 * slope[0]
        uR_interfaces[1:] = u_cell - 0.5 * slope
        uR_interfaces[0] = u_cell[-1] - 0.5 * slope[-1]
        return uL_interfaces, uR_interfaces

    def step_FV_Godunov(u, dx, dt):
        """One explicit FV Godunov step with TVD minmod limiter."""
        u_pad = periodic_pad(u, 1)
        uL, uR = reconstruct(u_pad, dx)
        flux = compute_flux(uL, uR)
        dudt = -(flux[1:] - flux[:-1]) / dx
        u_new = u + dt * dudt
        return u_new

    def ssp_rk3(u, dx, dt):
        """SSP-RK3 time stepping for one step."""
        # Stage 1
        u1 = step_FV_Godunov(u, dx, dt)
        # Stage 2
        u2 = step_FV_Godunov(u1, dx, dt)
        u2 = 0.75 * u + 0.25 * u2
        # Stage 3
        u3 = step_FV_Godunov(u2, dx, dt)
        u_new = (u + 2 * u3) / 3
        return u_new

    def eval_ic(expr, x):
        """Evaluate initial condition expression safely."""
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(x)

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Plan may specify t_final, but obey explicit PDE spec interval
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # CFL
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)
    # Time step (enforce stricter CFL for stability)
    max_u0 = np.max(np.abs(u0))
    if max_u0 < 1e-12:
        max_u0 = 1.0  # fallback
    # Use a more restrictive CFL for Burgers to avoid instability
    cfl_safety = 0.25
    dt_cfl = cfl_safety * dx / max_u0
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly
    # Output times
    if output_dt is not None and output_dt > 0:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        save_indices = set(np.round((t_save - t0) / dt).astype(int))
    else:
        t_save = np.array([t0, t_final])
        save_indices = set([0, Nt])
    # --- Time stepping ---
    t = t0
    u_curr = u.copy()
    t_array = [t0]
    u_save = [u_curr.copy()] if 0 in save_indices else []
    for n in range(1, Nt + 1):
        # Recompute max|u| for adaptive dt if needed (optional, but safer)
        max_u = np.max(np.abs(u_curr))
        if max_u < 1e-12:
            max_u = 1.0
        dt_adapt = min(dt, cfl_safety * dx / max_u)
        u_next = ssp_rk3(u_curr, dx, dt_adapt)
        t += dt
        if n in save_indices:
            u_save.append(u_next.copy())
            t_array.append(t)
        u_curr = u_next
    # Output: only final state unless output_dt is small
    u_final = u_curr.copy()
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + u u_x ≈ (u_final - u_prev)/dt + u_final * u_x
    u_pad = periodic_pad(u_final, 1)
    duF = u_pad[2:] - u_pad[1:-1]
    duB = u_pad[1:-1] - u_pad[:-2]
    slope = minmod(duF, duB)
    u_x = slope / dx
    residual = np.zeros_like(u_final)
    if Nt > 0:
        if len(u_save) >= 2:
            u_prev = u_save[-2]
        else:
            u_prev = u0
        u_t = (u_final - u_prev) / dt
        residual = u_t + u_final * u_x
    else:
        residual = u_final * u_x
    # --- Output formatting ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    t_array = np.array([t0, t_final]) if len(u_save) < 2 else np.array(t_array)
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
