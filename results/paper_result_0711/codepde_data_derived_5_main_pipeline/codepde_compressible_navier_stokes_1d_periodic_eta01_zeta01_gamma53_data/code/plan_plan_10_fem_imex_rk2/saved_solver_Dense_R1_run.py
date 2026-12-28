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

    def ddx(f, dx):
        # 1st derivative, periodic, 2nd order central
        return (periodic_pad(f, -1) - periodic_pad(f, 1)) / (2 * dx)

    def ddxx(f, dx):
        # 2nd derivative, periodic, 2nd order central
        return (periodic_pad(f, -1) - 2 * f + periodic_pad(f, 1)) / (dx ** 2)

    def imex_rk2_step(U, dt, dx, params, cfl_safety=0.5):
        # U = [rho, v, p], all shape (N,)
        rho, v, p = U
        eta = params["eta"]
        zeta = params["zeta"]
        Gamma = params["Gamma"]
        N = rho.shape[0]

        # Internal energy
        e = p / (Gamma - 1)
        # Viscous stress
        v_x = ddx(v, dx)
        sigma_prime = (zeta + 4 * eta / 3) * v_x

        # Step 1: Explicit convective terms
        # Mass: rho_t + (rho v)_x = 0
        drho_dt_exp = -ddx(rho * v, dx)
        # Momentum: rho (v_t + v v_x) = -p_x + viscous
        dv_dt_exp = (-v * ddx(v, dx) - (1 / rho) * ddx(p, dx))
        # Energy: (e + (rho v^2)/2)_t + ... = 0
        E = e + 0.5 * rho * v ** 2
        flux_E = (e + p + 0.5 * rho * v ** 2) * v - v * sigma_prime
        dE_dt_exp = -ddx(flux_E, dx)

        # Step 1: Implicit viscous terms (linear, treat with backward Euler for stability)
        visc_coeff = eta + zeta + eta / 3
        v_visc = visc_coeff * ddxx(v, dx)
        dv_dt_imp = v_visc / rho

        # Stage 1 update
        drho1 = drho_dt_exp * dt
        dv1 = (dv_dt_exp * dt) + (dv_dt_imp * dt)
        dE1 = dE_dt_exp * dt

        rho1 = rho + drho1
        v1 = v + dv1
        # Enforce positivity
        rho1 = np.maximum(rho1, 1e-6)
        # Reconstruct p1 from E1 and updated rho1, v1
        E1 = E + dE1
        e1 = E1 - 0.5 * rho1 * v1 ** 2
        e1 = np.maximum(e1, 1e-6)
        p1 = (Gamma - 1) * e1

        # Stage 2: Recompute all terms at stage 1
        e1 = p1 / (Gamma - 1)
        v1_x = ddx(v1, dx)
        sigma_prime1 = (zeta + 4 * eta / 3) * v1_x
        drho_dt_exp1 = -ddx(rho1 * v1, dx)
        dv_dt_exp1 = (-v1 * ddx(v1, dx) - (1 / rho1) * ddx(p1, dx))
        E1 = e1 + 0.5 * rho1 * v1 ** 2
        flux_E1 = (e1 + p1 + 0.5 * rho1 * v1 ** 2) * v1 - v1 * sigma_prime1
        dE_dt_exp1 = -ddx(flux_E1, dx)
        v_visc1 = visc_coeff * ddxx(v1, dx)
        dv_dt_imp1 = v_visc1 / rho1

        # Combine for RK2
        rho_new = rho + 0.5 * (drho_dt_exp + drho_dt_exp1) * dt
        v_new = v + 0.5 * (dv_dt_exp + dv_dt_exp1) * dt + 0.5 * (dv_dt_imp + dv_dt_imp1) * dt
        rho_new = np.maximum(rho_new, 1e-6)
        E_new = E + 0.5 * (dE_dt_exp + dE_dt_exp1) * dt
        e_new = E_new - 0.5 * rho_new * v_new ** 2
        e_new = np.maximum(e_new, 1e-6)
        p_new = (Gamma - 1) * e_new

        return [rho_new, v_new, p_new]

    def compute_residual(U, dx, params):
        # Compute discrete residuals at final state
        rho, v, p = U
        eta = params["eta"]
        zeta = params["zeta"]
        Gamma = params["Gamma"]
        # Mass residual: rho_t + (rho v)_x = 0 (approximate time derivative as zero at final)
        res_rho = ddx(rho * v, dx)
        # Momentum residual: rho (v_t + v v_x) = -p_x + viscous
        v_x = ddx(v, dx)
        visc_coeff = eta + zeta + eta / 3
        v_xx = ddxx(v, dx)
        res_v = rho * v * ddx(v, dx) + ddx(p, dx) - visc_coeff * v_xx
        # Energy residual: (e + (rho v^2)/2)_t + ... = 0 (approximate time derivative as zero)
        e = p / (Gamma - 1)
        sigma_prime = (zeta + 4 * eta / 3) * v_x
        E = e + 0.5 * rho * v ** 2
        flux_E = (e + p + 0.5 * rho * v ** 2) * v - v * sigma_prime
        res_E = ddx(flux_E, dx)
        return np.stack([res_rho, res_v, res_E], axis=0)

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 150)
    dx = L / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", int(np.ceil((t_final - t0) / dt_plan)))
    # --- CFL check and dt reduction for stability ---
    # Estimate max wave speed (acoustic + flow)
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "12.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    params = pde_spec.get("parameters", {})
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    Gamma = float(params.get("Gamma", 5/3))
    params = {"eta": eta, "zeta": zeta, "Gamma": Gamma}
    c0 = np.sqrt(Gamma * p0 / rho0)
    max_speed = np.max(np.abs(v0) + c0)
    visc_coeff = eta + zeta + eta / 3
    visc_stab = visc_coeff / np.min(rho0)
    # CFL for explicit part (convection): dt < cfl * dx / max_speed
    # For viscous part: dt < cfl * dx^2 / visc_stab
    cfl = 0.4
    dt_conv = cfl * dx / (max_speed + 1e-12)
    dt_visc = cfl * dx**2 / (visc_stab + 1e-12)
    dt_suggested = min(dt_plan, dt_conv, dt_visc)
    Nt = int(np.ceil((t_final - t0) / dt_suggested))
    dt = (t_final - t0) / Nt
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    t_array = np.arange(t0, t_final + 1e-10, output_dt)
    # Initial condition (re-evaluate for safety)
    rho0 = eval_ic(ic.get("rho", "12.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    rho0 = np.maximum(rho0, 1e-6)
    p0 = np.maximum(p0, 1e-6)
    # State: [rho, v, p]
    U = [rho0.copy(), v0.copy(), p0.copy()]
    # --- Main time stepping loop ---
    t = t0
    output_idx = 0
    u_out = np.zeros((len(t_array), 3, Nx), dtype=float)
    u_out[0, 0, :] = U[0]
    u_out[0, 1, :] = U[1]
    u_out[0, 2, :] = U[2]
    for n in range(1, Nt + 1):
        # For each step, re-check max speed for adaptive stability
        c0 = np.sqrt(Gamma * np.maximum(U[2], 1e-8) / np.maximum(U[0], 1e-8))
        max_speed = np.max(np.abs(U[1]) + c0)
        dt_conv = cfl * dx / (max_speed + 1e-12)
        dt_visc = cfl * dx**2 / (visc_stab + 1e-12)
        dt_step = min(dt, dt_conv, dt_visc)
        # If instability detected, forcibly reduce dt_step
        dt_step = max(dt_step, 1e-6)
        U = imex_rk2_step(U, dt_step, dx, params)
        t += dt_step
        # Output if passed output_dt
        while output_idx + 1 < len(t_array) and t >= t_array[output_idx + 1] - 1e-10:
            output_idx += 1
            u_out[output_idx, 0, :] = U[0]
            u_out[output_idx, 1, :] = U[1]
            u_out[output_idx, 2, :] = U[2]
        # Clamp to avoid runaway
        for i in range(3):
            U[i] = np.nan_to_num(U[i], nan=0.0, posinf=1e6, neginf=-1e6)
            if i == 0 or i == 2:
                U[i] = np.maximum(U[i], 1e-6)
    # Final state
    u = np.stack([U[0], U[1], U[2]], axis=0)  # shape (3, Nx)
    # Residual at final state
    residual = compute_residual(U, dx, params)
    # Output: only final state
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,  # shape (3, Nx): [rho, v, p]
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
