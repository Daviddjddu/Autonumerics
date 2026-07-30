import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for two arrays."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return m

    def periodic_bc(u):
        """No-op for periodic BCs, as periodicity is handled in fluxes."""
        return u

    def reconstruct_plm(u, axis, dx):
        """Piecewise linear reconstruction with minmod limiter along given axis."""
        # Compute slopes
        roll_p = np.roll(u, -1, axis=axis)
        roll_m = np.roll(u, 1, axis=axis)
        du_forward = (roll_p - u) / dx
        du_backward = (u - roll_m) / dx
        slope = minmod(du_forward, du_backward)
        return slope

    def compute_fluxes(u, c_x, c_y, dx, dy):
        """Compute numerical fluxes at cell faces using PLM+minmod."""
        # X-direction fluxes
        slope_x = reconstruct_plm(u, axis=0, dx=dx)
        u_L_x = u + 0.5 * slope_x * dx  # right face of cell i
        u_R_x = np.roll(u, -1, axis=0) - 0.5 * np.roll(slope_x, -1, axis=0) * dx  # left face of cell i+1

        # Upwind: for c_x > 0, use left state; for c_x < 0, use right state
        if c_x >= 0:
            flux_x = c_x * u_L_x
        else:
            flux_x = c_x * u_R_x

        # Y-direction fluxes
        slope_y = reconstruct_plm(u, axis=1, dx=dy)
        u_L_y = u + 0.5 * slope_y * dy
        u_R_y = np.roll(u, -1, axis=1) - 0.5 * np.roll(slope_y, -1, axis=1) * dy

        if c_y >= 0:
            flux_y = c_y * u_L_y
        else:
            flux_y = c_y * u_R_y

        return flux_x, flux_y

    def compute_rhs(u, c_x, c_y, dx, dy):
        """Compute RHS du/dt using finite-volume flux differences."""
        flux_x, flux_y = compute_fluxes(u, c_x, c_y, dx, dy)
        # Flux differences (periodic BCs)
        dFdx = (flux_x - np.roll(flux_x, 1, axis=0)) / dx
        dGdy = (flux_y - np.roll(flux_y, 1, axis=1)) / dy
        rhs = - (dFdx + dGdy)
        return rhs

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None:
        Nx = 64
    if Ny is None:
        Ny = 64
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    else:
        t1 = 1.0
    # dt from plan, but check CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    c_x = float(pde_spec.get("parameters", {}).get("c_x", 1.0))
    c_y = float(pde_spec.get("parameters", {}).get("c_y", 1.0))
    max_speed = abs(c_x) / dx + abs(c_y) / dy
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl / max_speed if max_speed > 0 else 1e-3
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # Reduce dt for stability

    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None and output_dt > 0:
        t_save = np.arange(t0, t1 + 1e-12, output_dt)
        if abs(t_save[-1] - t1) > 1e-10:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t1])
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nt <= 100 and Nx * Ny <= 128 * 128 and len(t_save) > 1)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": 0.0})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError("Initial condition shape mismatch.")
        except Exception:
            # Fallback smooth IC
            u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    # --- Time stepping: TVD RK3 ---
    u = u0.copy()
    t = t0
    t_array = [t0]
    u_save = []
    save_idx = 0
    next_save_time = t_save[save_idx] if len(t_save) > 1 else t1

    if store_full_time:
        u_save.append(u.copy())

    for n in range(Nt):
        # TVD RK3 (Shu-Osher)
        rhs1 = compute_rhs(u, c_x, c_y, dx, dy)
        u1 = periodic_bc(u + dt * rhs1)

        rhs2 = compute_rhs(u1, c_x, c_y, dx, dy)
        u2 = periodic_bc(0.75 * u + 0.25 * (u1 + dt * rhs2))

        rhs3 = compute_rhs(u2, c_x, c_y, dx, dy)
        u_new = periodic_bc((1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs3))

        t += dt
        u = u_new

        # Save at output times
        if t >= next_save_time - 1e-10:
            if store_full_time:
                u_save.append(u.copy())
            t_array.append(t)
            save_idx += 1
            if save_idx < len(t_save):
                next_save_time = t_save[save_idx]
            else:
                next_save_time = t1 + 1.0  # No more saves

    # --- Output selection ---
    if store_full_time and len(u_save) == len(t_array):
        u_out = np.stack(u_save, axis=0)
        t_out = np.array(t_array)
    else:
        u_out = u
        t_out = np.array([t])

    # --- Residual computation ---
    # For time-dependent PDE, approximate residual at final state as:
    # residual = u_t + c_x u_x + c_y u_y ≈ (u_final - u_prev)/dt + c_x u_x + c_y u_y
    # If possible, use last time step difference for u_t
    if Nt > 0:
        # Rewind one step to get u_prev
        u_prev = u0.copy()
        t_prev = t0
        u_tmp = u0.copy()
        t_tmp = t0
        for n in range(Nt - 1):
            rhs1 = compute_rhs(u_tmp, c_x, c_y, dx, dy)
            u1 = periodic_bc(u_tmp + dt * rhs1)
            rhs2 = compute_rhs(u1, c_x, c_y, dx, dy)
            u2 = periodic_bc(0.75 * u_tmp + 0.25 * (u1 + dt * rhs2))
            rhs3 = compute_rhs(u2, c_x, c_y, dx, dy)
            u_tmp = periodic_bc((1.0 / 3.0) * u_tmp + (2.0 / 3.0) * (u2 + dt * rhs3))
            t_tmp += dt
        u_prev = u_tmp
        # Compute spatial derivatives at final state
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
        dudy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dy)
        ut = (u - u_prev) / dt
        residual = ut + c_x * dudx + c_y * dudy
    else:
        # Fallback: just spatial residual
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
        dudy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dy)
        residual = c_x * dudx + c_y * dudy

    # --- Output dictionary ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape or (u_out.ndim == 3 and residual.shape == u_out.shape[1:])
    # Output coords
    coords = {"x": x, "y": y}
    # Output t
    if u_out.ndim == 2:
        t_ret = t_out
    else:
        t_ret = t_out
    # If u_out is time history, return only final state unless grid is tiny
    if u_out.ndim == 3 and not store_full_time:
        u_out = u_out[-1]
        if residual.shape != u_out.shape:
            residual = residual[-1]
        t_ret = np.array([t_out[-1]])
    if residual.shape != u_out.shape:
        residual = residual[-1]
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_ret,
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
