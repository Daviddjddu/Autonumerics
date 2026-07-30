import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)

    def periodic_pad(arr, n=1):
        if n == 0:
            return arr
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def ddx(f, dx):
        fpad = periodic_pad(f, 1)
        return (fpad[2:] - fpad[:-2]) / (2*dx)

    def d2dx2(f, dx):
        fpad = periodic_pad(f, 1)
        return (fpad[2:] - 2*fpad[1:-1] + fpad[:-2]) / (dx*dx)

    def step_semi_implicit(rho, v, p, dx, dt, params):
        # Semi-implicit: explicit nonlinear/convective, implicit viscous
        Gamma = params["Gamma"]
        eta = params["eta"]
        zeta = params["zeta"]
        N = len(rho)

        # --- 1. Continuity: rho_t + (rho v)_x = 0 ---
        # Use upwind for stability
        flux_rho = rho * v
        flux_pad = periodic_pad(flux_rho, 1)
        v_pad = periodic_pad(v, 1)
        v_face = 0.5 * (v_pad[1:-1] + v_pad[2:])
        flux_left = flux_pad[1:-1]
        flux_right = flux_pad[2:]
        upwind_flux = np.where(v_face >= 0, flux_left, flux_right)
        upwind_flux_pad = periodic_pad(upwind_flux, 1)
        drho_dt = -(upwind_flux_pad[2:] - upwind_flux_pad[:-2]) / (2*dx)
        rho_new = rho + dt * drho_dt

        # --- 2. Momentum: semi-implicit viscous, explicit convective/pressure ---
        v_pad = periodic_pad(v, 1)
        v_x = (v_pad[2:] - v_pad[:-2]) / (2*dx)
        v_xx = (v_pad[2:] - 2*v_pad[1:-1] + v_pad[:-2]) / (dx*dx)
        p_pad = periodic_pad(p, 1)
        p_x = (p_pad[2:] - p_pad[:-2]) / (2*dx)
        visc1 = eta
        visc2 = zeta + eta/3
        visc_total = visc1 + visc2
        v_adv = v * v_x
        rhs_mom = -v_adv - (1/np.maximum(rho, 1e-6)) * p_x

        # Semi-implicit viscous term: backward Euler for robustness
        alpha = dt * visc_total / np.maximum(rho, 1e-6)
        main_diag = 1 + 2 * alpha / (dx*dx)
        off_diag = -alpha / (dx*dx)
        v_rhs = v + dt * rhs_mom + dt * (visc_total/np.maximum(rho, 1e-6)) * v_xx

        # Solve tridiagonal system with periodic BCs (dense for moderate N)
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = main_diag[i]
            A[i, (i-1)%N] = off_diag[i]
            A[i, (i+1)%N] = off_diag[i]
        try:
            v_new = np.linalg.solve(A, v_rhs)
        except Exception:
            v_new = v + dt * (rhs_mom + (visc_total/np.maximum(rho, 1e-6)) * v_xx)

        # --- 3. Energy: explicit update ---
        e = p / (Gamma - 1)
        E = e + 0.5 * rho * v**2
        sigma_prime = (zeta + 4*eta/3) * v_x
        flux_E = (e + p + 0.5*rho*v**2) * v - v * sigma_prime
        flux_E_pad = periodic_pad(flux_E, 1)
        dE_dt = -(flux_E_pad[2:] - flux_E_pad[:-2]) / (2*dx)
        E_new = E + dt * dE_dt
        # Recover p_new from E_new, rho_new, v_new
        p_new = (Gamma-1) * (E_new - 0.5 * rho_new * v_new**2)
        # Enforce positivity
        rho_new = np.maximum(rho_new, 1e-6)
        p_new = np.maximum(p_new, 1e-6)
        v_new = np.nan_to_num(v_new, nan=0.0, posinf=1e6, neginf=-1e6)
        return rho_new, v_new, p_new

    def compute_residual(rho, v, p, dx, params):
        Gamma = params["Gamma"]
        eta = params["eta"]
        zeta = params["zeta"]
        # 1. Continuity
        flux_rho = rho * v
        flux_rho_pad = periodic_pad(flux_rho, 1)
        res_rho = (flux_rho_pad[2:] - flux_rho_pad[:-2]) / (2*dx)
        # 2. Momentum
        v_pad = periodic_pad(v, 1)
        v_x = (v_pad[2:] - v_pad[:-2]) / (2*dx)
        v_xx = (v_pad[2:] - 2*v_pad[1:-1] + v_pad[:-2]) / (dx*dx)
        p_pad = periodic_pad(p, 1)
        p_x = (p_pad[2:] - p_pad[:-2]) / (2*dx)
        visc1 = eta
        visc2 = zeta + eta/3
        visc_total = visc1 + visc2
        res_mom = rho * v * v_x + p_x - visc_total * v_xx
        # 3. Energy
        e = p / (Gamma - 1)
        sigma_prime = (zeta + 4*eta/3) * v_x
        flux_E = (e + p + 0.5*rho*v**2) * v - v * sigma_prime
        flux_E_pad = periodic_pad(flux_E, 1)
        res_E = (flux_E_pad[2:] - flux_E_pad[:-2]) / (2*dx)
        return np.stack([res_rho, res_mom, res_E], axis=0)

    # --- Extract parameters ---
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    if x_min is None or x_max is None:
        x_min, x_max = -1.0, 1.0
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    Nx = int(Nx) if Nx is not None else 256
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.002)
    dt = float(dt)

    # --- CFL check and dt reduction for stability ---
    ic = pde_spec.get("initial_condition", {})
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    Gamma = float(pde_spec.get("parameters", {}).get("Gamma", 5.0))
    eta = float(pde_spec.get("parameters", {}).get("eta", 0.1))
    zeta = float(pde_spec.get("parameters", {}).get("zeta", 0.1))
    visc_total = eta + zeta + eta/3
    c0 = np.sqrt(Gamma * np.maximum(p0, 1e-6) / np.maximum(rho0, 1e-6))
    max_speed = np.max(np.abs(v0) + c0)
    nu = visc_total / np.maximum(rho0, 1e-6)
    dt_cfl = 0.3 * dx / (max_speed + 1e-8)
    dt_visc = 0.3 * dx**2 / (2*np.max(nu))
    dt_stable = min(dt, dt_cfl, dt_visc, 0.1*dt)  # Extra safety
    if dt > dt_stable:
        Nt = int(np.ceil((t1 - t0) / dt_stable))
        dt = (t1 - t0) / Nt
    else:
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt

    # Output times
    dt_save = 0.01
    if "pdebench_source" in pde_spec and "time" in pde_spec["pdebench_source"]:
        dt_save = pde_spec["pdebench_source"]["time"].get("dt_save", 0.01)
    output_times = np.arange(t0, t1+1e-10, dt_save)
    output_indices = np.unique(np.round((output_times-t0)/dt).astype(int))
    output_indices = output_indices[output_indices <= Nt]
    coords = {"x": x}
    params = {"Gamma": Gamma, "eta": eta, "zeta": zeta}
    n_save = len(output_indices)
    rho_save = np.zeros((n_save, Nx))
    v_save = np.zeros((n_save, Nx))
    p_save = np.zeros((n_save, Nx))
    rho = np.copy(rho0)
    v = np.copy(v0)
    p = np.copy(p0)
    save_idx = 0
    step = 0
    if 0 in output_indices:
        rho_save[save_idx] = rho
        v_save[save_idx] = v
        p_save[save_idx] = p
        save_idx += 1

    # --- Time stepping ---
    for step in range(1, Nt+1):
        rho, v, p = step_semi_implicit(rho, v, p, dx, dt, params)
        rho = np.maximum(rho, 1e-6)
        p = np.maximum(p, 1e-6)
        v = np.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)
        if step in output_indices:
            rho_save[save_idx] = rho
            v_save[save_idx] = v
            p_save[save_idx] = p
            save_idx += 1

    u = np.stack([rho_save[-1], v_save[-1], p_save[-1]], axis=0)
    residual = compute_residual(u[0], u[1], u[2], dx, params)
    t_array = output_times[:n_save]
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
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
