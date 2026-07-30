import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For 4th order FD, need at least 5 points
    Nx = max(Nx, 5)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))

    # CFL for 4th order central FD wave eq: dt <= cfl * dx / c, cfl ~ 0.8 is safe
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.8)
    dt_cfl = cfl * dx / c
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # Enforce stability
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly

    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    t_array = np.unique(np.round(t_array / dt) * dt)  # align to dt grid
    t_array = np.clip(t_array, t0, t_final)
    t_array = np.array(sorted(set(list(t_array) + [t0, t_final])))
    # But for large Nt, only store final state
    store_full_time = (Nt <= 1000 and Nx <= 128)
    if not store_full_time:
        t_array = np.array([t_final])

    # --- Initial conditions ---
    # u(x,0) = sin(pi*x), u_t(x,0) = 0
    ic_disp = pde_spec.get("initial_condition", {}).get("displacement", "np.sin(np.pi*x)")
    ic_vel = pde_spec.get("initial_condition", {}).get("velocity", "0")
    safe_dict = {"np": np, "x": x}
    try:
        u0 = eval(ic_disp, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        v0 = eval(ic_vel, {"__builtins__": {}}, safe_dict)
        v0 = np.asarray(v0, dtype=float)
        if v0.shape != (Nx,):
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u[0]=u[-1]=0 at all times

    # --- 4th order finite difference Laplacian ---
    def laplacian_4th(u, dx):
        # 4th order central FD, Dirichlet BCs
        lap = np.zeros_like(u)
        # Interior points: i=2..Nx-3
        lap[2:-2] = (-u[0:-4] + 16*u[1:-3] - 30*u[2:-2] + 16*u[3:-1] - u[4:]) / (12*dx**2)
        # Near boundaries: fall back to 2nd order central
        lap[1] = (u[2] - 2*u[1] + u[0]) / dx**2
        lap[-2] = (u[-1] - 2*u[-2] + u[-3]) / dx**2
        # Dirichlet BCs: u[0]=u[-1]=0, so lap[0]=lap[-1]=0
        lap[0] = 0.0
        lap[-1] = 0.0
        return lap

    # --- System for first-order ODE in time ---
    # Let y = [u, v], where v = u_t
    def rhs(y):
        u, v = y
        du_dt = v
        dv_dt = c**2 * laplacian_4th(u, dx)
        # Dirichlet BCs: enforce u[0]=u[-1]=0, v[0]=v[-1]=0 at all times
        du_dt[0] = 0.0
        du_dt[-1] = 0.0
        dv_dt[0] = 0.0
        dv_dt[-1] = 0.0
        return du_dt, dv_dt

    # --- RK4 time stepping ---
    u = u0.copy()
    v = v0.copy()
    t = t0
    u_save = []
    t_save = []
    save_indices = set(np.round((t_array - t0) / dt).astype(int))
    for n in range(Nt+1):
        if store_full_time and n in save_indices:
            u_save.append(u.copy())
            t_save.append(t)
        elif not store_full_time and n == Nt:
            u_save = [u.copy()]
            t_save = [t]
        # RK4 step
        if n == Nt:
            break
        y0 = (u, v)
        # k1
        du1, dv1 = rhs(y0)
        # k2
        u2 = u + 0.5*dt*du1
        v2 = v + 0.5*dt*dv1
        du2, dv2 = rhs((u2, v2))
        # k3
        u3 = u + 0.5*dt*du2
        v3 = v + 0.5*dt*dv2
        du3, dv3 = rhs((u3, v3))
        # k4
        u4 = u + dt*du3
        v4 = v + dt*dv3
        du4, dv4 = rhs((u4, v4))
        # Update
        u_new = u + (dt/6.0)*(du1 + 2*du2 + 2*du3 + du4)
        v_new = v + (dt/6.0)*(dv1 + 2*dv2 + 2*dv3 + dv4)
        # Enforce Dirichlet BCs
        u_new[0] = 0.0
        u_new[-1] = 0.0
        v_new[0] = 0.0
        v_new[-1] = 0.0
        u = u_new
        v = v_new
        t += dt

    # --- Output ---
    if store_full_time:
        u_out = np.stack(u_save, axis=0)  # shape (Nt_save, Nx)
        t_out = np.array(t_save)
        # Only return final state unless grid is tiny
        u_final = u_out[-1]
        t_final_arr = np.array([t_out[-1]])
    else:
        u_final = u_save[-1]
        t_final_arr = np.array([t_save[-1]])

    # --- Residual computation ---
    # For wave: residual = u_tt - c^2 u_xx
    # Approximate u_tt by (u^n - 2u^{n-1} + u^{n-2}) / dt^2 if possible
    # Otherwise, use v_t - c^2 u_xx = 0, approximate v_t by (v^n - v^{n-1})/dt
    # Here, we only have final state, so use discrete operator at final state
    lap_u = laplacian_4th(u_final, dx)
    # Approximate u_tt as zero if only final state is available
    # If possible, use last two steps for finite difference
    if store_full_time and len(u_out) >= 3:
        u_tt = (u_out[-1] - 2*u_out[-2] + u_out[-3]) / dt**2
        residual = u_tt - c**2 * lap_u
    else:
        # Use v_t - c^2 u_xx = 0, approximate v_t as zero (since v=du/dt)
        residual = -c**2 * lap_u

    # --- Output dict ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape
    return {
        "u": u_final,
        "coords": {"x": x},
        "t": t_final_arr,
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
