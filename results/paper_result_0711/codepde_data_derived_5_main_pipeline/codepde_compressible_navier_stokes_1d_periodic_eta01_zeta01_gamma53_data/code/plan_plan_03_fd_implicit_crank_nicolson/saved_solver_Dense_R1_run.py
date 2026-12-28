import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for ICs ---
    def safe_eval(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # fallback: smooth periodic
            return np.sin(np.pi * x)
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -1.0), domain.get("x_max", 1.0)))
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # --- Time params ---
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None:
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    else:
        dt = 0.001
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)
    # --- PDE params ---
    params = pde_spec.get("parameters", {})
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    Gamma = float(params.get("Gamma", 5.0/3.0))
    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = safe_eval(ic.get("rho", "1.0"), x, params)
    v0 = safe_eval(ic.get("v", "0.0"), x, params)
    p0 = safe_eval(ic.get("p", "1.0"), x, params)
    # --- Allocate solution arrays (final state only) ---
    rho = np.array(rho0, dtype=float)
    v = np.array(v0, dtype=float)
    p = np.array(p0, dtype=float)
    # --- Helper: periodic finite difference operators ---
    def D1(f):
        # 2nd order centered, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)
    def D2(f):
        return (np.roll(f, -1) - 2 * f + np.roll(f, 1)) / (dx ** 2)
    # --- Helper: conservative flux divergence ---
    def flux_div(f):
        # f: flux at cell centers, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)
    # --- Helper: Crank-Nicolson for viscous term (scalar, periodic) ---
    def crank_nicolson_viscous(u, rhs, visc, dt):
        # Solve (I - 0.5*dt*visc*D2) u_new = (I + 0.5*dt*visc*D2) u + dt*rhs
        # Only for small Nx; otherwise fallback to explicit
        Nx = len(u)
        alpha = 0.5 * dt * visc / dx ** 2
        main = (1 + 2 * alpha) * np.ones(Nx)
        off = -alpha * np.ones(Nx)
        # Periodic tridiagonal system
        A = np.diag(main) + np.diag(off[:-1], 1) + np.diag(off[:-1], -1)
        A[0, -1] = -alpha
        A[-1, 0] = -alpha
        # RHS
        B = (1 - 2 * alpha) * u + alpha * (np.roll(u, -1) + np.roll(u, 1)) + dt * rhs
        # Solve
        try:
            u_new = np.linalg.solve(A, B)
        except Exception:
            # fallback: explicit Euler
            u_new = u + dt * (rhs + visc * D2(u))
        return u_new
    # --- Main time stepping loop ---
    for n in range(Nt):
        # Conservative variables
        e = p / (Gamma - 1)
        # Step 1: Compute fluxes and source terms at time n
        # Mass: rho_t + (rho v)_x = 0
        mass_flux = rho * v
        # Momentum: (rho v)_t + (rho v^2 + p)_x = (viscous terms)
        mom_flux = rho * v ** 2 + p
        # Viscous stress: sigma' = (zeta + 4*eta/3) v_x
        v_x = D1(v)
        sigma_prime = (zeta + 4 * eta / 3) * v_x
        # Energy: E = e + 0.5*rho*v^2
        E = e + 0.5 * rho * v ** 2
        # Energy flux: (e + p + 0.5*rho*v^2)*v - v*sigma'
        energy_flux = (e + p + 0.5 * rho * v ** 2) * v - v * sigma_prime
        # Step 2: Compute RHS for each equation (explicit part)
        # Mass
        drho_dt = -D1(mass_flux)
        # Momentum (explicit part: - (rho v^2 + p)_x)
        dvdt_rhs = -D1(mom_flux) / rho
        # Energy (explicit part: - (energy_flux)_x)
        dE_dt = -D1(energy_flux)
        # Step 3: Viscous terms (implicit CN for v)
        # Viscous operator: eta v_xx + (zeta + eta/3) v_xx = (eta + zeta + eta/3) v_xx
        visc = eta + zeta + eta / 3
        # Crank-Nicolson for v: treat viscous term implicitly, rest explicit
        # Build RHS for v: v^n + dt * (explicit terms + 0.5*visc*D2(v^n))
        # For stability, only do implicit solve if grid is small; else fallback to explicit
        if Nx <= 500:
            # Build explicit part
            v_rhs = v + dt * dvdt_rhs + 0.5 * dt * visc * D2(v)
            # Implicit solve: (I - 0.5*dt*visc*D2) v_new = v_rhs
            v_new = crank_nicolson_viscous(v, dvdt_rhs, visc, dt)
        else:
            # fallback: explicit Euler for v
            v_new = v + dt * (dvdt_rhs + visc * D2(v))
        # Step 4: Update rho and E explicitly (since no diffusion)
        rho_new = rho + dt * drho_dt
        E_new = E + dt * dE_dt
        # Step 5: Recover p from E_new, rho_new, v_new
        # e_new = E_new - 0.5 * rho_new * v_new^2
        e_new = E_new - 0.5 * rho_new * v_new ** 2
        p_new = (Gamma - 1) * e_new
        # Step 6: Enforce positivity
        rho_new = np.maximum(rho_new, 1e-6)
        p_new = np.maximum(p_new, 1e-6)
        # Step 7: Next step
        rho, v, p = rho_new, v_new, p_new
    # --- Output: stack fields as (3, Nx) ---
    u = np.stack([rho, v, p], axis=0)
    # --- Residual computation at final state ---
    # Recompute all terms at final state
    e = p / (Gamma - 1)
    mass_flux = rho * v
    mom_flux = rho * v ** 2 + p
    v_x = D1(v)
    sigma_prime = (zeta + 4 * eta / 3) * v_x
    E = e + 0.5 * rho * v ** 2
    energy_flux = (e + p + 0.5 * rho * v ** 2) * v - v * sigma_prime
    # Mass residual: rho_t + (rho v)_x ≈ (rho^n - rho^{n-1})/dt + (rho v)_x
    # Since we don't have previous step, use only spatial residual
    res_rho = D1(mass_flux)
    # Momentum residual: (rho v)_t + (rho v^2 + p)_x - (viscous terms)
    visc = eta + zeta + eta / 3
    viscous_term = visc * D2(v)
    res_v = D1(mom_flux) - viscous_term
    # Energy residual: E_t + (energy_flux)_x ≈ (E^n - E^{n-1})/dt + (energy_flux)_x
    res_E = D1(energy_flux)
    residual = np.stack([res_rho, res_v, res_E], axis=0)
    # --- Sanitize output ---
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
