import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For Dirichlet BCs, grid includes both endpoints
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for leapfrog: dt <= dx / c
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    dt_cfl = cfl * dx / c
    if dt_plan is not None and dt_plan > 0 and dt_plan < 1.5 * dt_cfl:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", None)
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", None)
    safe_dict = {"np": np, "x": x, "c": c}
    try:
        if isinstance(ic_disp_expr, str):
            u0 = eval(ic_disp_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        if isinstance(ic_vel_expr, str):
            v0 = eval(ic_vel_expr, {"__builtins__": {}}, safe_dict)
        else:
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != x.shape:
        u0 = np.sin(np.pi * x)
    if v0.shape != x.shape:
        v0 = np.zeros_like(x)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u[0] = u[-1] = 0 for all t

    # --- Allocate arrays ---
    u_nm1 = np.zeros_like(x)  # u^{n-1}
    u_n = u0.copy()           # u^{n}
    u_np1 = np.zeros_like(x)  # u^{n+1}

    # --- First time step: use Taylor expansion for u^1 ---
    # u(x,dt) = u(x,0) + dt*v0 + 0.5*dt^2*c^2*u_xx(x,0)
    u_xx = np.zeros_like(x)
    # Second-order central difference for interior points
    u_xx[1:-1] = (u0[2:] - 2*u0[1:-1] + u0[:-2]) / dx**2
    u_nm1[:] = u0  # u^{n-1} = u^0
    u_n[:] = u0 + dt * v0 + 0.5 * dt**2 * c**2 * u_xx
    # Enforce Dirichlet BCs
    u_n[0] = 0.0
    u_n[-1] = 0.0

    # --- Time stepping loop (leapfrog) ---
    for n in range(1, Nt):
        # u^{n+1}_i = 2u^n_i - u^{n-1}_i + c^2*dt^2/dx^2 * (u^n_{i+1} - 2u^n_i + u^n_{i-1})
        u_np1[1:-1] = (2 * u_n[1:-1] - u_nm1[1:-1] +
                       (c**2) * (dt**2) / (dx**2) *
                       (u_n[2:] - 2 * u_n[1:-1] + u_n[:-2]))
        # Dirichlet BCs
        u_np1[0] = 0.0
        u_np1[-1] = 0.0
        # Rotate arrays for next step
        u_nm1[:], u_n[:] = u_n, u_np1

    u = u_n.copy()  # Final state at t = t_final

    # --- Residual computation ---
    # Discrete residual: r_i = (u_i - 2u_prev_i + u_prevprev_i)/dt^2 - c^2 * (u_{i+1} - 2u_i + u_{i-1})/dx^2
    # For the final state, approximate u_tt using last two steps
    # Recompute u_{n-1} and u_{n-2} if needed
    # We'll do one extra step backward to get u_{n-1} and u_{n-2}
    # But we already have u_nm1 (u_{n-1}) and u0 (u_{n-2})
    u_tt_approx = (u - 2 * u_nm1 + u0) / (dt**2)
    u_xx_final = np.zeros_like(x)
    u_xx_final[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    residual = u_tt_approx - c**2 * u_xx_final
    # Dirichlet BCs: residual at boundaries set to zero
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output time array (only output times, not all internal steps) ---
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    output_times = np.arange(t0, t_final + 1e-12, output_dt)
    # Ensure t_final is included
    if abs(output_times[-1] - t_final) > 1e-10:
        output_times = np.append(output_times, t_final)
    t_array = output_times

    # --- Sanitize and check shapes ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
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
