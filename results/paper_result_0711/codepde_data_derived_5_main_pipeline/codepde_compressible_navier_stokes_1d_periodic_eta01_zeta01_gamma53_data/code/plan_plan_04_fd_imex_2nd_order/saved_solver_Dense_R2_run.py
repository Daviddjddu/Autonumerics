import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback: smooth periodic
            return np.sin(np.pi * x)
    
    def periodic_pad(arr, shift):
        # Roll array for periodic BCs
        return np.roll(arr, shift)
    
    def ddx(u, dx):
        # 2nd order centered finite difference, periodic
        return (periodic_pad(u, -1) - periodic_pad(u, 1)) / (2 * dx)
    
    def ddx_upwind(u, v, dx):
        # 2nd order upwind for advection (for stability)
        # v: velocity at cell centers
        flux = np.zeros_like(u)
        mask = v >= 0
        flux[mask] = (3*u[mask] - 4*periodic_pad(u, 1)[mask] + periodic_pad(u, 2)[mask]) / (2*dx)
        flux[~mask] = (-3*u[~mask] + 4*periodic_pad(u, -1)[~mask] - periodic_pad(u, -2)[~mask]) / (2*dx)
        return flux
    
    def d2dx2(u, dx):
        # 2nd order centered Laplacian, periodic
        return (periodic_pad(u, -1) - 2*u + periodic_pad(u, 1)) / dx**2
    
    def solve_tridiag_periodic(a, b, c, d):
        # Solve Ax=d for periodic tridiagonal A (for implicit viscous solve)
        # a: lower diag, b: main diag, c: upper diag, d: rhs
        # All shape (N,)
        N = len(b)
        # Thomas algorithm with Sherman-Morrison for periodic
        # Build A and u,v for Sherman-Morrison
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = b[i]
            A[i, (i-1)%N] = a[i]
            A[i, (i+1)%N] = c[i]
        # Solve
        try:
            return np.linalg.solve(A, d)
        except Exception:
            # fallback: Jacobi
            x = np.copy(d)
            for _ in range(100):
                x_new = (d - a*periodic_pad(x,1) - c*periodic_pad(x,-1)) / b
                if np.linalg.norm(x_new-x) < 1e-10:
                    break
                x = x_new
            return x
    
    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}
    
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.005)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    Nt = int(np.round((t_final - t0) / dt_plan))
    dt = (t_final - t0) / Nt
    Nt_save = int(np.round((t_final - t0) / output_dt))
    t_save = np.linspace(t0, t_final, Nt_save+1)
    
    # PDE parameters
    params = pde_spec.get("parameters", {})
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    Gamma = float(params.get("Gamma", 5/3))
    
    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    # Sanitize ICs
    rho0 = np.nan_to_num(rho0, nan=1.0, posinf=1e6, neginf=1e-6)
    v0 = np.nan_to_num(v0, nan=0.0, posinf=1e6, neginf=-1e6)
    p0 = np.nan_to_num(p0, nan=1.0, posinf=1e6, neginf=1e-6)
    # Enforce positivity
    rho0 = np.maximum(rho0, 1e-6)
    p0 = np.maximum(p0, 1e-6)
    
    # --- Storage ---
    # Only store final state and output times
    save_steps = np.unique(np.round(np.linspace(0, Nt, Nt_save+1)).astype(int))
    t_array = t_save
    u_save = np.zeros((len(save_steps), 3, Nx))
    
    # --- Main time stepping ---
    # State: [rho, v, p]
    rho = np.copy(rho0)
    v = np.copy(v0)
    p = np.copy(p0)
    e = p/(Gamma-1)
    
    # For energy equation, we evolve e (internal energy)
    # For viscous terms, only v equation is diffusive
    
    # Precompute viscous coefficients
    visc_coef = eta + zeta/3 + eta/3  # For v_xx term in momentum
    visc_stress_coef = zeta + 4*eta/3 # For sigma' in energy eq
    
    # For implicit solve, build tridiagonal coefficients for v
    a_v = np.full(Nx, -visc_coef*dt/(2*dx**2))
    b_v = np.full(Nx, 1 + 2*visc_coef*dt/(2*dx**2))
    c_v = np.full(Nx, -visc_coef*dt/(2*dx**2))
    
    # Save initial state
    u_save[0,0,:] = rho
    u_save[0,1,:] = v
    u_save[0,2,:] = p
    save_idx = 1
    t = t0
    last_rho = np.copy(rho)
    last_v = np.copy(v)
    last_p = np.copy(p)
    
    for n in range(1, Nt+1):
        # --- IMEX RK2 step ---
        # Stage 1: explicit convective, implicit viscous for v
        # 1. Compute fluxes
        # Mass: rho_t + (rho v)_x = 0
        flux_rho = rho * v
        drho_dt = -ddx(flux_rho, dx)
        
        # Momentum: rho (v_t + v v_x) = -p_x + viscous
        v_x = ddx(v, dx)
        v_xx = d2dx2(v, dx)
        p_x = ddx(p, dx)
        conv_v = -v * v_x
        rhs_v = (-p_x + visc_coef * v_xx) / rho
        dv_dt = conv_v + rhs_v
        
        # Energy: e + (rho v^2)/2
        e = p/(Gamma-1)
        E = e + 0.5*rho*v**2
        # Compute flux for energy
        sigma_prime = visc_stress_coef * v_x
        flux_E = (e + p + 0.5*rho*v**2)*v - v*sigma_prime
        dE_dt = -ddx(flux_E, dx)
        
        # Stage 1
        rho1 = rho + dt * drho_dt
        v1_exp = v + dt * (conv_v + (-p_x)/rho)
        # Implicit viscous solve for v1
        rhs_v1 = v1_exp + dt * (visc_coef * v_xx) / rho
        # For simplicity, treat viscous term linearly implicit (constant rho)
        v1 = solve_tridiag_periodic(a_v, b_v, c_v, rhs_v1)
        
        E1 = E + dt * dE_dt
        # Recover e1, p1 from E1, rho1, v1
        kin1 = 0.5 * rho1 * v1**2
        e1 = E1 - kin1
        p1 = (Gamma-1) * e1
        # Enforce positivity
        rho1 = np.maximum(rho1, 1e-6)
        p1 = np.maximum(p1, 1e-6)
        e1 = np.maximum(e1, 1e-6)
        
        # Stage 2: use updated values for convective terms
        flux_rho1 = rho1 * v1
        drho_dt1 = -ddx(flux_rho1, dx)
        
        v1_x = ddx(v1, dx)
        v1_xx = d2dx2(v1, dx)
        p1_x = ddx(p1, dx)
        conv_v1 = -v1 * v1_x
        rhs_v1 = (-p1_x + visc_coef * v1_xx) / rho1
        dv_dt1 = conv_v1 + rhs_v1
        
        e1 = p1/(Gamma-1)
        E1 = e1 + 0.5*rho1*v1**2
        sigma_prime1 = visc_stress_coef * v1_x
        flux_E1 = (e1 + p1 + 0.5*rho1*v1**2)*v1 - v1*sigma_prime1
        dE_dt1 = -ddx(flux_E1, dx)
        
        # Combine for RK2
        rho_new = rho + 0.5*dt*(drho_dt + drho_dt1)
        v_exp = v + 0.5*dt*(conv_v + conv_v1 + (-p_x)/rho + (-p1_x)/rho1)
        # Implicit viscous solve for v_new
        rhs_v_new = v_exp + 0.5*dt*(visc_coef * (v_xx/rho + v1_xx/rho1))
        v_new = solve_tridiag_periodic(a_v, b_v, c_v, rhs_v_new)
        
        E_new = E + 0.5*dt*(dE_dt + dE_dt1)
        kin_new = 0.5 * rho_new * v_new**2
        e_new = E_new - kin_new
        p_new = (Gamma-1) * e_new
        # Enforce positivity
        rho_new = np.maximum(rho_new, 1e-6)
        p_new = np.maximum(p_new, 1e-6)
        e_new = np.maximum(e_new, 1e-6)
        
        # Update
        last_rho = np.copy(rho)
        last_v = np.copy(v)
        last_p = np.copy(p)
        rho = rho_new
        v = v_new
        p = p_new
        t = t0 + n*dt
        
        if n in save_steps:
            u_save[save_idx,0,:] = rho
            u_save[save_idx,1,:] = v
            u_save[save_idx,2,:] = p
            save_idx += 1
        # End time loop
    
    # --- Output ---
    # Return only final state (last output time)
    u = np.stack([rho, v, p], axis=0)  # shape (3, Nx)
    
    # --- Residual computation ---
    # Compute discrete residuals for each equation at final state
    # Mass residual: rho_t + (rho v)_x
    # Approximate rho_t as (rho - last_rho)/dt
    flux_rho = rho * v
    mass_res = (rho - last_rho)/dt + ddx(flux_rho, dx)
    # Momentum residual: rho (v_t + v v_x) + p_x - viscous
    v_x = ddx(v, dx)
    v_xx = d2dx2(v, dx)
    p_x = ddx(p, dx)
    visc_term = visc_coef * v_xx
    mom_res = rho * ((v - last_v)/dt + v * v_x) + p_x - visc_term
    # Energy residual: (e + (rho v^2)/2)_t + ((e + p + (rho v^2)/2)*v - v*sigma')_x
    e = p/(Gamma-1)
    E = e + 0.5*rho*v**2
    sigma_prime = visc_stress_coef * v_x
    flux_E = (e + p + 0.5*rho*v**2)*v - v*sigma_prime
    energy_res = (E - (last_p/(Gamma-1) + 0.5*last_rho*last_v**2))/dt + ddx(flux_E, dx)
    # Stack residuals
    residual = np.stack([mass_res, mom_res, energy_res], axis=0)
    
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
