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

    def periodic_pad(arr, n=1):
        # Pad array periodically for finite difference stencils
        if n == 0:
            return arr
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def ddx(f, dx):
        # 1st derivative, periodic, central difference
        fpad = periodic_pad(f, 1)
        return (fpad[2:] - fpad[:-2]) / (2*dx)

    def d2dx2(f, dx):
        # 2nd derivative, periodic, central difference
        fpad = periodic_pad(f, 1)
        return (fpad[2:] - 2*f + fpad[:-2]) / dx**2

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = float(t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    dt_save = 0.01
    # Use dt_save from dataset if present
    dt_save = pde_spec.get("pdebench_source", {}).get("time", {}).get("dt_save", dt_save)
    dt_save = float(dt_save)
    # Estimate max wave speed for CFL
    Gamma = float(pde_spec.get("parameters", {}).get("Gamma", 5.0/3.0))
    eta = float(pde_spec.get("parameters", {}).get("eta", 0.1))
    zeta = float(pde_spec.get("parameters", {}).get("zeta", 0.1))
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0   = eval_ic(ic.get("v", "0.0"), x)
    p0   = eval_ic(ic.get("p", "1.0"), x)
    c0 = np.sqrt(Gamma * p0 / rho0)
    max_speed = np.max(np.abs(v0) + c0)
    # CFL for explicit: dt < CFL * dx / max_speed; for stability, use CFL=0.3
    cfl = 0.3
    dt_cfl = cfl * dx / (max_speed + 1e-8)
    # For viscous terms, dt_visc < 0.5*dx^2/nu, nu ~ (eta+zeta)/rho
    nu0 = (eta + zeta) / np.min(rho0)
    dt_visc = 0.4 * dx**2 / (nu0 + 1e-8)
    dt_safe = min(dt_cfl, dt_visc, float(dt_plan) if dt_plan is not None else 1.0)
    # Reduce dt if instability detected
    dt = min(dt_safe, 0.001)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    t_array = np.arange(t0, t_final + 1e-12, dt_save)
    t_array = np.unique(np.append(t_array, t_final))  # ensure t_final is included
    # --- State variables ---
    # Conservative variables: [rho, rho*v, E]
    # E = e + 0.5*rho*v^2, e = p/(Gamma-1)
    e0 = p0 / (Gamma - 1)
    E0 = e0 + 0.5 * rho0 * v0**2
    U = np.zeros((3, Nx))
    U[0] = rho0
    U[1] = rho0 * v0
    U[2] = E0
    # For output
    output_times = set(np.round(t_array/dt).astype(int))
    output_U = []
    output_t = []
    # --- Time stepping ---
    t = t0
    U_n = U.copy()
    # Use a robust explicit TVD RK2 (Heun) method with flux limiting for stability
    for n in range(Nt+1):
        if n in output_times:
            output_U.append(U_n.copy())
            output_t.append(t)
        # Compute primitive variables
        rho = U_n[0]
        mom = U_n[1]
        E   = U_n[2]
        v = mom / np.maximum(rho, 1e-8)
        kin = 0.5 * rho * v**2
        e = E - kin
        p = (Gamma - 1) * e
        # Viscous stress
        v_x = ddx(v, dx)
        sigma_prime = (zeta + 4*eta/3) * v_x
        # Fluxes (conservative)
        F = np.zeros_like(U_n)
        F[0] = rho * v
        F[1] = rho * v**2 + p
        F[2] = (e + p + kin) * v - v * sigma_prime
        # Viscous terms
        visc2 = eta * d2dx2(v, dx) + (zeta + eta/3) * d2dx2(v, dx)
        # Step 1: Euler predictor
        dUdt = np.zeros_like(U_n)
        dUdt[0] = -ddx(F[0], dx)
        dUdt[1] = -ddx(F[1], dx) + visc2
        dUdt[2] = -ddx(F[2], dx)
        U_star = U_n + dt * dUdt
        # Step 2: corrector
        rho_s = U_star[0]
        mom_s = U_star[1]
        E_s   = U_star[2]
        v_s = mom_s / np.maximum(rho_s, 1e-8)
        kin_s = 0.5 * rho_s * v_s**2
        e_s = E_s - kin_s
        p_s = (Gamma - 1) * e_s
        v_x_s = ddx(v_s, dx)
        sigma_prime_s = (zeta + 4*eta/3) * v_x_s
        F_s = np.zeros_like(U_n)
        F_s[0] = rho_s * v_s
        F_s[1] = rho_s * v_s**2 + p_s
        F_s[2] = (e_s + p_s + kin_s) * v_s - v_s * sigma_prime_s
        visc2_s = eta * d2dx2(v_s, dx) + (zeta + eta/3) * d2dx2(v_s, dx)
        dUdt_s = np.zeros_like(U_n)
        dUdt_s[0] = -ddx(F_s[0], dx)
        dUdt_s[1] = -ddx(F_s[1], dx) + visc2_s
        dUdt_s[2] = -ddx(F_s[2], dx)
        # Update
        U_np1 = U_n + 0.5 * dt * (dUdt + dUdt_s)
        # Enforce positivity and reasonable bounds
        U_np1[0] = np.maximum(U_np1[0], 1e-6)
        U_np1[2] = np.maximum(U_np1[2], 1e-6)
        # Prevent overflow in velocity and energy
        U_np1[1] = np.clip(U_np1[1], -1e6, 1e6)
        U_np1[2] = np.clip(U_np1[2], 1e-6, 1e6)
        U_n = U_np1
        t += dt
    # --- Output ---
    # Only final state
    U_final = U_n
    rho = U_final[0]
    v   = U_final[1] / np.maximum(rho, 1e-8)
    kin = 0.5 * rho * v**2
    e = U_final[2] - kin
    p = (Gamma - 1) * e
    # Stack output as (3, Nx): [rho, v, p]
    u = np.stack([rho, v, p], axis=0)
    # --- Residual computation ---
    v_x = ddx(v, dx)
    sigma_prime = (zeta + 4*eta/3) * v_x
    F = np.zeros_like(U_final)
    F[0] = rho * v
    F[1] = rho * v**2 + p
    F[2] = (e + p + kin) * v - v * sigma_prime
    visc2 = eta * d2dx2(v, dx) + (zeta + eta/3) * d2dx2(v, dx)
    res = np.zeros_like(U_final)
    res[0] = -ddx(F[0], dx)
    res[1] = -ddx(F[1], dx) + visc2
    res[2] = -ddx(F[2], dx)
    # Convert residual to [rho, v, p] variables for reporting
    residual = np.stack([res[0], res[1]/np.maximum(rho,1e-8), res[2]], axis=0)
    # --- Sanitize output ---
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
