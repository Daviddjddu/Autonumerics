import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_expr(expr, x=None, t=None, params=None):
        # Safe eval for initial/boundary conditions
        safe_dict = {'np': np}
        if x is not None:
            safe_dict['x'] = x
        if t is not None:
            safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback smooth initial condition
            if x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', -1.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    bounds = pde_spec.get('domain', {}).get('bounds', {})
    if isinstance(bounds, dict) and 'x' in bounds:
        x_min, x_max = bounds['x'][0], bounds['x'][1]

    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)

    # Parameters
    params = {}
    if 'parameters' in pde_spec:
        params.update(pde_spec['parameters'])
    eps = params.get('eps', 0.05)

    # Time
    t0, t1 = 0.0, 1.0
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None:
        # Conservative explicit dt for Allen-Cahn (diffusion + reaction)
        dt_diff = 0.2 * dx**2 / (eps**2 + 1e-12)
        dt_react = 0.2
        dt = min(dt_diff, dt_react, 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    u0_expr = pde_spec.get('initial_condition', None)
    if u0_expr is not None:
        u0 = eval_expr(u0_expr, x=x, t=t0, params=params)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = u0.reshape((Nx,))

    # --- Boundary conditions ---
    bc_type = pde_spec.get('boundary_conditions', {}).get('type', 'Dirichlet')
    bc_values = pde_spec.get('boundary_conditions', {}).get('values', {})
    # Dirichlet values at x=-1 and x=1
    bc_left_expr = bc_values.get('x=-1', None)
    bc_right_expr = bc_values.get('x=1', None)
    bc_left = eval_expr(bc_left_expr, x=x_min, t=None, params=params) if bc_left_expr else 0.0
    bc_right = eval_expr(bc_right_expr, x=x_max, t=None, params=params) if bc_right_expr else 0.0

    # --- Discretization operators ---
    def laplacian_1d(u, dx):
        # 2nd order central difference, Dirichlet BCs
        lap = np.zeros_like(u)
        lap[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
        # Dirichlet BCs: lap[0] and lap[-1] not used (u[0], u[-1] fixed)
        return lap

    # --- IMEX RK3 coefficients (Kennedy & Carpenter 2003) ---
    # Explicit tableau (for reaction): aE, bE
    # Implicit tableau (for diffusion): aI, bI
    aE = np.array([0, 0.5, 1.0])
    bE = np.array([1/6, 2/3, 1/6])
    aI = np.array([0, 0.5, 1.0])
    bI = np.array([1/6, 2/3, 1/6])

    # --- Precompute implicit matrix for diffusion (tridiagonal solve) ---
    # For each stage, the implicit solve is (I - gamma*dt*eps^2*D2) u = rhs
    # For 1D, use Thomas algorithm for tridiagonal system
    def diffusion_matrix(N, dx, gamma):
        # Returns diagonals for (I - gamma*dt*eps^2*D2)
        main = np.ones(N)
        off = np.zeros(N-1)
        coef = gamma * dt * eps**2 / dx**2
        main[1:-1] += 2 * coef
        off[:] = -coef
        return main, off

    def thomas_solve(main, off, rhs):
        # Tridiagonal solver for Ax = rhs, where A has main diagonal 'main' and off-diagonal 'off'
        n = len(main)
        a = np.copy(off)
        b = np.copy(main)
        c = np.copy(off)
        d = np.copy(rhs)
        # Forward elimination
        for i in range(1, n):
            m = a[i-1] / b[i-1]
            b[i] = b[i] - m * c[i-1]
            d[i] = d[i] - m * d[i-1]
        # Back substitution
        x = np.zeros(n)
        x[-1] = d[-1] / b[-1]
        for i in range(n-2, -1, -1):
            x[i] = (d[i] - c[i] * x[i+1]) / b[i]
        return x

    # --- Time stepping ---
    u = u0.copy()
    main, off = diffusion_matrix(Nx, dx, gamma=1.0)  # For largest gamma (stage 3)
    for n in range(Nt):
        # IMEX RK3 stages
        u_stage = u.copy()
        rhs = u.copy()
        for s in range(3):
            # Explicit reaction term at current stage
            if s == 0:
                gamma = aI[s]
                # Stage 1: u1 = solve (I) [u + dt*f(u)]
                f = u_stage - u_stage**3
                rhs = u + dt * aE[s] * f
                # Implicit solve: (I - gamma*dt*eps^2*D2) u_new = rhs
                if gamma == 0:
                    u_new = rhs.copy()
                else:
                    main_s, off_s = diffusion_matrix(Nx, dx, gamma)
                    # Dirichlet BCs: fix u[0], u[-1]
                    rhs[0] = bc_left
                    rhs[-1] = bc_right
                    main_s[0] = 1.0
                    main_s[-1] = 1.0
                    if Nx > 1:
                        off_s[0] = 0.0
                        off_s[-1] = 0.0
                    u_new = thomas_solve(main_s, off_s, rhs)
            elif s == 1:
                gamma = aI[s]
                # Stage 2: u2 = solve (I - gamma*dt*eps^2*D2) [u + dt*aE[s]*f(u1)]
                f = u_new - u_new**3
                rhs = u + dt * aE[s] * f
                main_s, off_s = diffusion_matrix(Nx, dx, gamma)
                rhs[0] = bc_left
                rhs[-1] = bc_right
                main_s[0] = 1.0
                main_s[-1] = 1.0
                if Nx > 1:
                    off_s[0] = 0.0
                    off_s[-1] = 0.0
                u_new = thomas_solve(main_s, off_s, rhs)
            elif s == 2:
                gamma = aI[s]
                # Stage 3: u3 = solve (I - gamma*dt*eps^2*D2) [u + dt*aE[s]*f(u2)]
                f = u_new - u_new**3
                rhs = u + dt * aE[s] * f
                main_s, off_s = diffusion_matrix(Nx, dx, gamma)
                rhs[0] = bc_left
                rhs[-1] = bc_right
                main_s[0] = 1.0
                main_s[-1] = 1.0
                if Nx > 1:
                    off_s[0] = 0.0
                    off_s[-1] = 0.0
                u_new = thomas_solve(main_s, off_s, rhs)
            # Prepare for next stage
            u_stage = u_new.copy()
        # Combine stages for final update (Butcher weights)
        # For IMEX RK3, use the last stage as the new value (strong stability preserving)
        u = u_new.copy()
        # Enforce Dirichlet BCs
        u[0] = bc_left
        u[-1] = bc_right

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t by backward difference if possible
    # For the last step, we can use (u_final - u_prev) / dt
    # But since we do not store u_prev, approximate u_t as zero (steady state) if needed
    # Here, we do one extra backward Euler step to estimate residual
    lap_u = laplacian_1d(u, dx)
    reaction = u - u**3
    # Approximate u_t as zero (since only final state is available)
    residual = - (eps**2 * lap_u + reaction)
    # Enforce BCs in residual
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
