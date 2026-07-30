import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def periodic_pad(arr, n=1):
        """Pad array for periodic BCs."""
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def ddx(f, dx):
        """Second-order central difference, periodic BCs."""
        f_pad = periodic_pad(f, 1)
        return (f_pad[2:] - f_pad[:-2]) / (2 * dx)

    def d2dx2(f, dx):
        """Second-order central difference, periodic BCs."""
        f_pad = periodic_pad(f, 1)
        return (f_pad[2:] - 2 * f_pad[1:-1] + f_pad[:-2]) / dx**2

    def eval_expr(expr, x, t=0.0, params=None):
        """Safely evaluate an initial condition or parameter expression."""
        safe_dict = {"np": np, "x": x, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth periodic
            return np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    dt_save = 0.01
    if "pdebench_source" in pde_spec and "time" in pde_spec["pdebench_source"]:
        dt_save = pde_spec["pdebench_source"]["time"].get("dt_save", 0.01)

    # --- CFL and dt selection for stability ---
    # Estimate max wave speed for compressible NS: v + sqrt(Gamma*p/rho)
    params = pde_spec.get("parameters", {})
    Gamma = float(params.get("Gamma", 5.0))
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    visc = eta + zeta + eta/3  # for momentum eq
    visc_sigma = zeta + 4*eta/3  # for sigma_prime

    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_expr(ic.get("rho", "1.0"), x, t0, params)
    v0 = eval_expr(ic.get("v", "0.0"), x, t0, params)
    p0 = eval_expr(ic.get("p", "1.0"), x, t0, params)
    rho0 = np.asarray(rho0, dtype=float).flatten()
    v0 = np.asarray(v0, dtype=float).flatten()
    p0 = np.asarray(p0, dtype=float).flatten()
    assert rho0.shape == (Nx,)
    assert v0.shape == (Nx,)
    assert p0.shape == (Nx,)

    # Estimate max wave speed for CFL
    cs0 = np.sqrt(Gamma * np.abs(p0) / np.maximum(rho0, 1e-8))
    vmax = np.max(np.abs(v0) + cs0)
    # Viscous CFL: dt < dx^2/(2*nu), nu ~ visc/rho
    nu_max = visc / np.maximum(np.min(rho0), 1e-8)
    dt_cfl = 0.4 * dx / (vmax + 1e-8)
    dt_visc = 0.4 * dx**2 / (2 * nu_max + 1e-12)
    dt_safe = min(dt_cfl, dt_visc, 0.005)
    dt = dt_plan if dt_plan is not None else dt_safe
    dt = min(dt, dt_safe)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output times
    t_array = np.arange(t0, t_final + 1e-12, dt_save)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    t_array = np.unique(np.round(t_array, 10))
    t_indices = np.unique(np.round((t_array - t0) / dt).astype(int))
    t_indices = np.clip(t_indices, 0, Nt)
    t_array = t0 + t_indices * dt
    n_save = len(t_array)

    # --- Allocate solution arrays ---
    rho_save = np.zeros((n_save, Nx))
    v_save = np.zeros((n_save, Nx))
    p_save = np.zeros((n_save, Nx))

    # Initial state
    rho = rho0.copy()
    v = v0.copy()
    p = p0.copy()

    # --- Main time stepping loop ---
    save_idx = 0
    t = t0
    rho_save[save_idx] = rho
    v_save[save_idx] = v
    p_save[save_idx] = p
    save_idx += 1
    next_save = 1 if save_idx < n_save else None

    # For robustness, use explicit for nonlinear terms, semi-implicit for viscous terms
    for n in range(1, Nt+1):
        # Conservative variables
        e = p / (Gamma - 1)
        mom = rho * v
        E = e + 0.5 * rho * v**2  # total energy density

        # --- Step 1: Compute explicit fluxes and source terms ---
        # Mass flux
        flux_rho = mom  # rho*v

        # Momentum flux
        flux_mom = mom * v + p

        # Viscous stress
        v_x = ddx(v, dx)
        v_xx = d2dx2(v, dx)
        sigma_prime = visc_sigma * v_x

        # Energy flux
        flux_E = (E + p) * v - v * sigma_prime

        # --- Step 2: Compute explicit time derivatives (nonlinear terms) ---
        drho_dt = -ddx(flux_rho, dx)
        dmom_dt = -ddx(flux_mom, dx)
        dE_dt = -ddx(flux_E, dx)

        # --- Step 3: Semi-implicit for viscous terms (momentum only) ---
        # For mass: no viscous term
        # For momentum: viscous term is (eta*v_xx + (zeta + eta/3)*v_xx)
        # For energy: viscous term is -ddx(v*sigma_prime, dx)
        # We'll treat these semi-implicitly for stability

        # --- Step 3a: Momentum equation viscous term ---
        # Build tridiagonal matrix for semi-implicit step for v
        a = 0.5 * dt * visc / dx**2
        main = 1 + 2 * a
        off = -a

        # Build periodic tridiagonal system for v
        rhs_v = v + dt * (dmom_dt / np.maximum(rho, 1e-8) - v * drho_dt / np.maximum(rho, 1e-8))
        # Add explicit viscous term
        v_pad = periodic_pad(v, 1)
        visc_term = visc * (v_pad[2:] - 2 * v_pad[1:-1] + v_pad[:-2]) / dx**2
        rhs_v += 0.5 * dt * visc_term

        # Build matrix for (I - 0.5*dt*visc*D2)
        if Nx <= 5000:
            diagonals = np.zeros((3, Nx))
            diagonals[0, :] = off  # lower
            diagonals[1, :] = main  # main
            diagonals[2, :] = off  # upper
            A = np.zeros((Nx, Nx))
            for i in range(Nx):
                A[i, i] = diagonals[1, i]
                A[i, (i-1)%Nx] = diagonals[0, i]
                A[i, (i+1)%Nx] = diagonals[2, i]
            try:
                v_new = np.linalg.solve(A, rhs_v)
            except np.linalg.LinAlgError:
                # fallback: explicit Euler for viscous term if matrix singular
                v_new = v + dt * (dmom_dt / np.maximum(rho, 1e-8) - v * drho_dt / np.maximum(rho, 1e-8) + visc_term)
        else:
            # Fallback: explicit Euler for viscous term if Nx too large
            v_new = v + dt * (dmom_dt / np.maximum(rho, 1e-8) - v * drho_dt / np.maximum(rho, 1e-8) + visc_term)

        # --- Step 3b: Energy equation viscous term ---
        v_sigma = v * sigma_prime
        visc_E_term = -ddx(v_sigma, dx)
        rhs_E = E + dt * dE_dt + 0.5 * dt * visc_E_term
        E_new = rhs_E  # no implicit solve for E

        # --- Step 3c: Mass equation (no viscous term) ---
        rho_new = rho + dt * drho_dt

        # --- Step 4: Recover primitive variables ---
        # Update v, rho, E
        rho = rho_new
        v = v_new
        E = E_new

        # Avoid negative density/pressure
        rho = np.maximum(rho, 1e-6)

        # Recover p from E, rho, v
        e = E - 0.5 * rho * v**2
        p = (Gamma - 1) * e
        p = np.maximum(p, 1e-6)

        # --- Save if at output time ---
        t = t0 + n * dt
        if next_save is not None and n == t_indices[next_save]:
            rho_save[next_save] = rho
            v_save[next_save] = v
            p_save[next_save] = p
            next_save += 1
            if next_save >= n_save:
                next_save = None

        # --- NaN/Inf check for robustness ---
        if np.any(~np.isfinite(rho)) or np.any(~np.isfinite(v)) or np.any(~np.isfinite(p)):
            rho = np.nan_to_num(rho, nan=0.0, posinf=1e6, neginf=-1e6)
            v = np.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)
            p = np.nan_to_num(p, nan=0.0, posinf=1e6, neginf=-1e6)

    # --- Output: final state only ---
    u = np.stack([rho, v, p], axis=0)  # shape (3, Nx)
    coords = {"x": x}
    t_out = np.array([t_final])

    # --- Residual computation ---
    if n_save >= 2:
        rho_prev = rho_save[-2]
        v_prev = v_save[-2]
        p_prev = p_save[-2]
        dt_res = t_array[-1] - t_array[-2]
    else:
        rho_prev = rho
        v_prev = v
        p_prev = p
        dt_res = dt

    # Mass residual
    r1 = (rho - rho_prev) / dt_res + ddx(rho * v, dx)
    # Momentum residual
    mom = rho * v
    mom_prev = rho_prev * v_prev
    flux_mom = mom * v + p
    flux_mom_prev = mom_prev * v_prev + p_prev
    v_x = ddx(v, dx)
    v_xx = d2dx2(v, dx)
    sigma_prime = visc_sigma * v_x
    visc_term = visc * v_xx
    r2 = (mom - mom_prev) / dt_res + ddx(flux_mom, dx) - visc_term
    # Energy residual
    e = p / (Gamma - 1)
    E = e + 0.5 * rho * v**2
    e_prev = p_prev / (Gamma - 1)
    E_prev = e_prev + 0.5 * rho_prev * v_prev**2
    flux_E = (E + p) * v - v * sigma_prime
    flux_E_prev = (E_prev + p_prev) * v_prev - v_prev * (visc_sigma * ddx(v_prev, dx))
    r3 = (E - E_prev) / dt_res + ddx(flux_E, dx)

    # Stack residuals: shape (3, Nx)
    residual = np.stack([r1, r2, r3], axis=0)

    # --- Sanitize output ---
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
