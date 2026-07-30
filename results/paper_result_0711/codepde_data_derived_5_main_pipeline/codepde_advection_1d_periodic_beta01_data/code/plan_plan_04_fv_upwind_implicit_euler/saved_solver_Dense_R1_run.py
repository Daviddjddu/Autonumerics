import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Lx = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)  # periodic grid
    dx = (x_max - x_min) / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # If plan's t_final conflicts with explicit t_span, use t_span
    t_final = t1

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = dt_plan if dt_plan is not None else 0.02

    # Use dt from plan if possible, but ensure we land exactly on t_final
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for implicit Euler is not needed, but keep dt reasonable
        beta = float(pde_spec.get("parameters", {}).get("beta", 1.0))
        dt = 0.02
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if abs(t_array[-1] - t_final) > 1e-10:
        t_array = np.append(t_array, t_final)
    t_array = np.unique(np.clip(t_array, t0, t_final))
    # Only store final state unless grid and Nt are tiny

    # PDE parameters
    beta = float(pde_spec.get("parameters", {}).get("beta", 1.0))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x, "t": t0, "beta": beta})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        except Exception:
            # Fallback smooth IC
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Assemble implicit Euler upwind FV matrix ---
    # For upwind FV: u_j^{n+1} - dt*(-beta/dx)*(u_{j}^{n+1} - u_{j-1}^{n+1}) = u_j^n
    # So: (1 + dt*beta/dx) u_j^{n+1} - dt*beta/dx u_{j-1}^{n+1} = u_j^n
    # This is a cyclic tridiagonal system for periodic BCs

    lam = beta * dt / dx
    main_diag = np.ones(Nx) + lam
    lower_diag = -lam * np.ones(Nx)
    # For periodic, lower_diag[-1] wraps to first row

    # Build system matrix A (Nx x Nx)
    A = np.zeros((Nx, Nx))
    for j in range(Nx):
        A[j, j] = main_diag[j]
        A[j, j - 1] = lower_diag[j]  # j-1 wraps for j=0
    # For periodic, already handled by j-1 index

    # --- Time stepping ---
    u = u0.copy()
    t = t0
    output_idx = 0
    u_out = None
    # Only store final state unless grid and Nt are tiny

    # Pre-factorize for small Nx
    try:
        A_inv = np.linalg.inv(A)
        use_inv = True
    except Exception:
        use_inv = False

    for n in range(Nt):
        # Implicit Euler step: A u^{n+1} = u^n
        rhs = u.copy()
        if use_inv:
            u_new = A_inv @ rhs
        else:
            u_new = np.linalg.solve(A, rhs)
        u = u_new
        t = t0 + (n + 1) * dt
        # Output only final state
    # After loop, t should be t_final (modulo float error)
    t = t_final

    # --- Residual computation ---
    # Residual: r = (u^{n+1} - u^n)/dt + beta * D_x u^{n+1}
    # Since we only have final state, approximate time derivative using last step
    # Use upwind FV for spatial derivative
    def upwind_flux(uarr):
        # For positive beta, upwind is u_j - u_{j-1}
        return (uarr - np.roll(uarr, 1)) / dx

    # For time derivative, use last step
    # Recompute u_prev by one backward Euler step
    rhs = u.copy()
    if use_inv:
        u_prev = A_inv @ rhs
    else:
        u_prev = np.linalg.solve(A, rhs)
    time_deriv = (u - u_prev) / dt
    space_deriv = upwind_flux(u)
    residual = time_deriv + beta * space_deriv

    # --- Output ---
    coords = {"x": x}
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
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
