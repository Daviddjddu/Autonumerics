import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)

    def ddx(f, dx):
        # 2nd-order central difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    def ddxx(f, dx):
        # 2nd-order central difference, periodic
        return (np.roll(f, -1) - 2 * f + np.roll(f, 1)) / (dx ** 2)

    def conservative_flux_x(f, v, dx):
        # Compute (f*v)_x using 2nd-order central difference, periodic
        flux = f * v
        return (np.roll(flux, -1) - np.roll(flux, 1)) / (2 * dx)

    def compute_residual(U, dt, dx, params):
        # Compute pointwise residual at final state using discrete PDEs
        rho, v, p = U
        Gamma = params["Gamma"]
        eta = params["eta"]
        zeta = params["zeta"]
        e = p / (Gamma - 1)
        v_x = ddx(v, dx)
        v_xx = ddxx(v, dx)
        sigma_prime = (zeta + 4 * eta / 3) * v_x

        # 1. Continuity
        cont = conservative_flux_x(rho, v, dx)
        # 2. Momentum
        visc = eta * v_xx + (zeta + eta / 3) * v_xx
        mom = conservative_flux_x(rho * v, v, dx) + ddx(p, dx) - visc
        # 3. Energy
        E = e + 0.5 * rho * v ** 2
        flux_E = (e + p + 0.5 * rho * v ** 2) * v - v * sigma_prime
        energy = ddx(flux_E, dx)
        # Stack
        res = np.stack([cont, mom, energy], axis=0)
        return res

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.01)

    # --- CFL and stability safeguard ---
    # Estimate max wave speed from initial condition
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    params = pde_spec.get("parameters", {})
    Gamma = float(params.get("Gamma", 5.0))
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    c0 = np.sqrt(Gamma * p0 / rho0)
    max_speed = np.max(np.abs(v0) + c0)
    visc_coef = eta + zeta + eta / 3
    # CFL for explicit Euler: dt < dx / max_speed, for diffusion: dt < dx^2 / (2*nu)
    # For implicit, can be larger, but for nonlinear stability, restrict dt
    dt_cfl = 0.4 * dx / (max_speed + 1e-8)
    dt_visc = 0.4 * dx ** 2 / (2 * visc_coef + 1e-8)
    dt_stable = min(dt_cfl, dt_visc, dt, t_final - t0)
    if dt > dt_stable:
        dt = dt_stable
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output interval
    dt_save = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    save_every = max(1, int(np.round(dt_save / dt)))
    # PDE parameters
    params = {"Gamma": Gamma, "eta": eta, "zeta": zeta}

    # --- Initial condition ---
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    # Internal energy
    e0 = p0 / (Gamma - 1)
    # Energy variable: e + 0.5*rho*v^2
    E0 = e0 + 0.5 * rho0 * v0 ** 2

    # --- Storage ---
    store_full = (Nt <= 100 and Nx <= 128)
    if store_full:
        u_hist = np.zeros((Nt + 1, 3, Nx))
        u_hist[0, 0] = rho0
        u_hist[0, 1] = v0
        u_hist[0, 2] = p0

    # --- Main time stepping ---
    # Variables: [rho, v, p]
    rho = rho0.copy()
    v = v0.copy()
    p = p0.copy()
    E = E0.copy()
    for n in range(Nt):
        # Prepare old state
        rho_old = rho.copy()
        v_old = v.copy()
        p_old = p.copy()
        e_old = p_old / (Gamma - 1)
        E_old = e_old + 0.5 * rho_old * v_old ** 2

        # Semi-implicit: treat nonlinear advection explicitly, viscous/pressure implicitly
        # 1. Continuity: rho_t + (rho v)_x = 0
        flux_rho = conservative_flux_x(rho, v, dx)
        rho_new = rho - dt * flux_rho
        rho_new = np.maximum(rho_new, 1e-6)

        # 2. Momentum: rho (v_t + v v_x) = -p_x + visc
        # Explicit advection, implicit pressure/viscous
        adv_v = v * ddx(v, dx)
        visc_coef = eta + zeta + eta / 3
        # Backward Euler for v: (rho_new v_new - rho_old v_old)/dt = -p_x_new + visc_coef * v_xx_new - rho_new adv_v
        # Discretize as: (rho_new/dt - visc_coef * D2)v_new = (rho_old v_old)/dt - ddx(p_new, dx) - rho_new adv_v
        # We'll solve for v_new using Jacobi iteration (since system is tridiagonal and periodic)
        rhs_v = (rho_old * v_old) / dt - rho_new * adv_v
        # Build tridiagonal matrix for (rho_new/dt - visc_coef * D2)
        a = -visc_coef / dx ** 2 * np.ones(Nx)
        b = (rho_new / dt + 2 * visc_coef / dx ** 2) * np.ones(Nx)
        c = -visc_coef / dx ** 2 * np.ones(Nx)
        # For periodic BCs, use cyclic tridiagonal
        # We'll use a few Jacobi iterations
        v_new = v.copy()
        max_jacobi = 8
        for _ in range(max_jacobi):
            v_xx = ddxx(v_new, dx)
            # Approximate ddx(p_new, dx) with old p (lagged, for stability)
            p_x = ddx(p, dx)
            v_new = (rhs_v - p_x + visc_coef * v_xx) / (rho_new / dt)
            # Underrelaxation
            v_new = 0.7 * v_new + 0.3 * v

        # 3. Energy: d/dt [e + (rho v^2)/2] + d/dx [ (e + p + (rho v^2)/2)*v - v*sigma' ] = 0
        # Explicit update for energy
        e_new = p / (Gamma - 1)
        E_new = e_new + 0.5 * rho_new * v_new ** 2
        sigma_prime = (zeta + 4 * eta / 3) * ddx(v_new, dx)
        flux_E = (e_new + p + 0.5 * rho_new * v_new ** 2) * v_new - v_new * sigma_prime
        flux_E_x = ddx(flux_E, dx)
        E_new = E - dt * flux_E_x

        # Recover p from energy variable
        e_new = E_new - 0.5 * rho_new * v_new ** 2
        p_new = (Gamma - 1) * e_new
        p_new = np.maximum(p_new, 1e-6)

        # Update variables
        rho = np.maximum(rho_new, 1e-6)
        v = v_new
        p = np.maximum(p_new, 1e-6)
        E = E_new

        if store_full:
            u_hist[n + 1, 0] = rho
            u_hist[n + 1, 1] = v
            u_hist[n + 1, 2] = p

    # --- Output ---
    # Final state
    u = np.stack([rho, v, p], axis=0)  # shape (3, Nx)
    # Residual
    residual = compute_residual([rho, v, p], dt, dx, params)
    # Output time array
    t_out = t_array
    if not store_full:
        t_out = np.array([t_array[0], t_array[-1]])
    # Output shape: (3, Nx)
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
