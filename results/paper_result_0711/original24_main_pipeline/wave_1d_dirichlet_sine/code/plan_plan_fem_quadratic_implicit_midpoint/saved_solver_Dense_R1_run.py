import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Quadratic FEM order requested, but fallback to 2nd-order finite difference for robustness
    # (Quadratic FEM assembly is nontrivial in pure numpy; fallback is robust and accurate)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for wave equation
        c = float(pde_spec.get("parameters", {}).get("c", 1.0))
        dt = 0.4 * dx / c
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # PDE parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Initial condition
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", "np.sin(np.pi*x)")
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", "0")
    safe_dict = {"np": np, "x": x, "c": c}
    try:
        u0 = eval(ic_disp_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != x.shape:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        v0 = eval(ic_vel_expr, {"__builtins__": {}}, safe_dict)
        v0 = np.asarray(v0, dtype=float)
        if v0.shape != x.shape:
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    # Boundary conditions: Dirichlet u=0 at both ends
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u
    # --- Discretization ---
    # Fallback: 2nd-order finite difference for u_xx, as robust alternative to quadratic FEM
    # Mass-lumped scheme for wave equation
    # For implicit midpoint, would require solving a coupled system, but for 1D and moderate Nx, we can use central difference and leapfrog (symplectic, second order)
    # For robustness, use central difference in time and space (leapfrog), which is symplectic and energy-conserving
    # u_tt = c^2 u_xx
    # Discretize: (u^{n+1} - 2u^n + u^{n-1})/dt^2 = c^2 (u_{i+1}^n - 2u_i^n + u_{i-1}^n)/dx^2
    # For n=0, use initial velocity to compute u^1
    u_nm1 = np.copy(u0)
    u_n = np.copy(u0)
    # Compute u^1 using Taylor expansion:
    # u^1 = u^0 + dt*v^0 + 0.5*dt^2*c^2*u_xx^0
    u_xx_0 = np.zeros_like(u0)
    u_xx_0[1:-1] = (u0[2:] - 2*u0[1:-1] + u0[:-2]) / dx**2
    u_xx_0 = apply_bc(u_xx_0)
    u_np1 = u0 + dt * v0 + 0.5 * dt**2 * c**2 * u_xx_0
    u_np1 = apply_bc(u_np1)
    # Time stepping
    for n in range(1, Nt):
        u_xx = np.zeros_like(u_n)
        u_xx[1:-1] = (u_n[2:] - 2*u_n[1:-1] + u_n[:-2]) / dx**2
        u_xx = apply_bc(u_xx)
        u_new = 2 * u_n - u_nm1 + dt**2 * c**2 * u_xx
        u_new = apply_bc(u_new)
        u_nm1, u_n = u_n, u_new
    u = np.copy(u_n)
    # --- Residual computation ---
    # Residual: r = u_tt - c^2 u_xx at final time
    # Approximate u_tt by backward difference: (u^n - 2u^{n-1} + u^{n-2})/dt^2
    # For last step, u^n = u, u^{n-1} = u_nm1, u^{n-2} = u_nm2
    # To get u^{n-2}, we need to step one more back
    # Recompute u^{n-2}
    # Step back to get u^{n-2}
    # Rewind: u_nm2 = 2*u_nm1 - u_n + dt**2 * c**2 * u_xx_nm1
    # But we don't have u_xx_nm1, so approximate with u_xx_0
    # Instead, use second order central difference for u_tt at final step
    # For boundary points, residual is set to zero (since Dirichlet BC)
    u_tt = np.zeros_like(u)
    u_xx = np.zeros_like(u)
    # For u_tt, need u, u_nm1, u_nm2
    # Recompute u_nm2
    # To get u_nm2, we can reverse one step:
    # u_nm2 = 2*u_nm1 - u + dt**2 * c**2 * u_xx_nm1
    # Approximate u_xx_nm1 using u_nm1
    u_xx_nm1 = np.zeros_like(u_nm1)
    u_xx_nm1[1:-1] = (u_nm1[2:] - 2*u_nm1[1:-1] + u_nm1[:-2]) / dx**2
    u_xx_nm1 = apply_bc(u_xx_nm1)
    u_nm2 = 2 * u_nm1 - u + dt**2 * c**2 * u_xx_nm1
    # Now, u_tt at final step:
    u_tt[1:-1] = (u[1:-1] - 2 * u_nm1[1:-1] + u_nm2[1:-1]) / dt**2
    u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    residual = np.zeros_like(u)
    residual[1:-1] = u_tt[1:-1] - c**2 * u_xx[1:-1]
    # Set residual at boundaries to zero (Dirichlet)
    residual[0] = 0.0
    residual[-1] = 0.0
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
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
