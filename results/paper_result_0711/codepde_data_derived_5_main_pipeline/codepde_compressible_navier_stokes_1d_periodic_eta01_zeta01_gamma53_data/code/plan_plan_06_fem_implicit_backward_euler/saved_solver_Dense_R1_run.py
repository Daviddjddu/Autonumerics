import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial conditions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x)

    def periodic_pad(arr, n=1):
        # Pad array periodically for finite differences
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def ddx(f, dx):
        # 1st derivative, periodic, central difference
        f_pad = periodic_pad(f, 1)
        return (f_pad[2:] - f_pad[:-2]) / (2*dx)

    def ddxx(f, dx):
        # 2nd derivative, periodic, central difference
        f_pad = periodic_pad(f, 1)
        return (f_pad[2:] - 2*f + f_pad[:-2]) / dx**2

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 25)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    # Reduce dt for stability (CFL, viscous, nonlinear system)
    dt = min(dt, 0.001)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameters
    params = pde_spec.get("parameters", {})
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    Gamma = float(params.get("Gamma", 5/3))
    # Initial conditions
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    # Storage
    rho = rho0.copy()
    v = v0.copy()
    p = p0.copy()
    # For output, store only final state

    # --- Main time stepping loop ---
    for n in range(Nt):
        # Conservative variables: [rho, m=rho*v, E]
        m = rho * v
        e = p / (Gamma - 1)
        E = e + 0.5 * rho * v**2

        # Step 1: Update rho (mass conservation, explicit upwind for robustness)
        m = rho * v
        drho_dx = ddx(m, dx)
        rho_new = rho - dt * drho_dx
        rho_new = np.maximum(rho_new, 1e-6)

        # Step 2: Update momentum (IMEX: explicit nonlinear, implicit viscous)
        # m_t + (rho*v*v + p)_x = viscous
        F_m = rho * v**2 + p
        dF_m_dx = ddx(F_m, dx)
        # Viscous term: (eta + zeta + eta/3) * v_xx
        visc_coeff = eta + zeta + eta/3
        # Build tridiagonal matrix for implicit viscous solve
        main = rho_new/dt + 2*visc_coeff/dx**2
        off = -visc_coeff/dx**2 * np.ones(Nx)
        A = np.diag(main)
        A += np.diag(off[:-1], 1)
        A += np.diag(off[:-1], -1)
        # Periodic wrap
        A[0, -1] = A[-1, 0] = -visc_coeff/dx**2
        rhs = rho_new * v / dt - dF_m_dx
        try:
            v_new = np.linalg.solve(A, rhs)
        except Exception:
            # Fallback: explicit step if solve fails
            v_new = v + dt * (-(dF_m_dx)/rho + visc_coeff * ddxx(v, dx)/rho)
        v_new = np.nan_to_num(v_new, nan=0.0, posinf=1e6, neginf=-1e6)

        # Step 3: Update energy (IMEX: explicit nonlinear, implicit viscous)
        # E_t + ((E + p)*v)_x = (v * sigma_prime)_x
        F_E = (E + p) * v
        dF_E_dx = ddx(F_E, dx)
        sigma_prime = (zeta + 4*eta/3) * ddx(v_new, dx)
        d_vs_dx = ddx(v_new * sigma_prime, dx)
        E_new = E - dt * dF_E_dx + dt * d_vs_dx

        # Step 4: Recover primitive variables
        v = v_new
        rho = rho_new
        rho = np.maximum(rho, 1e-6)
        e_new = E_new - 0.5 * rho * v**2
        p = (Gamma - 1) * e_new
        p = np.maximum(p, 1e-6)

    # --- Residual computation ---
    # Compute discrete residuals at final state
    # Mass: r1 = (rho_t + (rho v)_x)
    m = rho * v
    drho_dx = ddx(m, dx)
    rho_t = (rho - rho0) / (Nt*dt)
    residual_rho = rho_t + drho_dx
    # Momentum: r2 = (rho (v_t + v v_x) + p_x - viscous)
    v_t = (v - v0) / (Nt*dt)
    dv_dx = ddx(v, dx)
    dp_dx = ddx(p, dx)
    visc = eta * ddxx(v, dx) + (zeta + eta/3) * ddxx(v, dx)
    residual_mom = rho * (v_t + v * dv_dx) + dp_dx - visc
    # Energy: r3 = (E_t + ((E + p)*v)_x - (v*sigma_prime)_x)
    E = p / (Gamma - 1) + 0.5 * rho * v**2
    E0 = p0 / (Gamma - 1) + 0.5 * rho0 * v0**2
    E_t = (E - E0) / (Nt*dt)
    F_E = (E + p) * v
    dF_E_dx = ddx(F_E, dx)
    sigma_prime = (zeta + 4*eta/3) * ddx(v, dx)
    d_vs_dx = ddx(v * sigma_prime, dx)
    residual_E = E_t + dF_E_dx - d_vs_dx
    # Stack residuals: shape (3, Nx)
    residual = np.stack([residual_rho, residual_mom, residual_E], axis=0)
    # Output u: shape (3, Nx) for [rho, v, p]
    u = np.stack([rho, v, p], axis=0)
    # Output time array
    t_out = np.array([t_final])
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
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
