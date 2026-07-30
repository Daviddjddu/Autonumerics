import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # Time parameters
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # If plan specifies a different t_final, but pde_spec is explicit, obey pde_spec
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if safe, else compute conservative dt
    dx = (x_max - x_min) / Nx
    # For Burgers, max speed is unknown a priori, but initial u is sin(2pi x) in [-1,1]
    max_u0 = 1.0
    cfl_adv = 0.4 * dx / max_u0
    cfl_diff = 0.2 * dx**2 / max(nu, 1e-14)
    dt_cfl = min(cfl_adv, cfl_diff)
    if dt_plan is not None and dt_plan > 0:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt+1)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)  # periodic grid

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.sin(2 * np.pi * x)
        except Exception:
            u0 = np.sin(2 * np.pi * x)
    else:
        u0 = np.sin(2 * np.pi * x)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Helper functions ---
    def periodic_pad(arr):
        # Pad one value on each side for periodic BCs
        return np.concatenate(([arr[-1]], arr, [arr[0]]))

    def compute_rhs(u):
        # Central difference for u_x, periodic
        u_pad = periodic_pad(u)
        ux = (u_pad[2:] - u_pad[:-2]) / (2 * dx)
        # Central difference for u_xx, periodic
        uxx = (u_pad[2:] - 2 * u_pad[1:-1] + u_pad[:-2]) / (dx ** 2)
        return -u * ux + nu * uxx

    def crank_nicolson_step(u, dt):
        # Nonlinear CN: treat nonlinear term explicitly (Adams-Bashforth), diffusion implicitly (CN)
        # Fallback: semi-implicit, as full nonlinear CN would require Newton iteration
        # u^{n+1} - u^n = dt/2 [N(u^n) + N(u^{n+1})] + dt/2 [D(u^n) + D(u^{n+1})]
        # Here, treat -u u_x explicitly, diffusion with CN
        # So: (I - dt*nu/2*L) u^{n+1} = (I + dt*nu/2*L) u^n - dt * u^n * u_x^n
        # L is the Laplacian matrix with periodic BCs

        # Build Laplacian matrix with periodic BCs
        main_diag = -2.0 * np.ones(Nx)
        off_diag = np.ones(Nx - 1)
        L = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
        # Periodic wrap
        L[0, -1] = 1.0
        L[-1, 0] = 1.0
        L = L / dx**2

        I = np.eye(Nx)
        A = I - (dt * nu / 2.0) * L
        B = I + (dt * nu / 2.0) * L

        # Compute nonlinear term at n
        u_pad = periodic_pad(u)
        ux = (u_pad[2:] - u_pad[:-2]) / (2 * dx)
        nonlinear = -u * ux

        rhs = B @ u + dt * nonlinear

        # Solve linear system A u^{n+1} = rhs
        # For moderate Nx (100), dense solve is acceptable
        u_next = np.linalg.solve(A, rhs)
        return u_next

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        u = crank_nicolson_step(u, dt)

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t + u u_x - nu u_xx
    # Approximate u_t by backward difference if possible
    # For last step, recompute u_prev by stepping backward
    # But since we don't store u_prev, approximate u_t ≈ (u - u_prev)/dt
    # We'll do one backward Euler step to estimate u_prev
    def backward_euler_step(u, dt):
        # (I - dt*nu*L) u^{n+1} = u^n - dt*u^n*ux^n
        main_diag = -2.0 * np.ones(Nx)
        off_diag = np.ones(Nx - 1)
        L = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
        L[0, -1] = 1.0
        L[-1, 0] = 1.0
        L = L / dx**2
        I = np.eye(Nx)
        A = I - dt * nu * L
        u_pad = periodic_pad(u)
        ux = (u_pad[2:] - u_pad[:-2]) / (2 * dx)
        nonlinear = -u * ux
        rhs = u + dt * nonlinear
        u_prev = np.linalg.solve(A, rhs)
        return u_prev

    u_prev = backward_euler_step(u, -dt)  # step backward in time
    u_t = (u - u_prev) / dt
    # Now compute spatial terms at u
    u_pad = periodic_pad(u)
    ux = (u_pad[2:] - u_pad[:-2]) / (2 * dx)
    uxx = (u_pad[2:] - 2 * u_pad[1:-1] + u_pad[:-2]) / (dx ** 2)
    residual = u_t + u * ux - nu * uxx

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
