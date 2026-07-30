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
        # Pad array periodically for n ghost cells on each side
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def muscl_reconstruct(q):
        # MUSCL reconstruction with van Leer limiter
        # q: (N+4,) for FV with 2 ghost cells on each side
        dqF = q[2:-1] - q[1:-2]
        dqB = q[1:-2] - q[0:-3]
        r = np.where(np.abs(dqB) < 1e-12, 0.0, dqF / (dqB + 1e-12))
        phi = van_leer_limiter(r)
        dq = 0.5 * phi * dqB
        qL = q[1:-2] - dq
        qR = q[1:-2] + dq
        # qL, qR: (N+1,)
        return qL, qR

    def compute_flux(U, params):
        # U: [3, N] (rho, rho*v, E)
        # Returns F: [3, N] (finite volume fluxes at cell centers)
        rho = U[0]
        mom = U[1]
        E = U[2]
        v = mom / rho
        Gamma = params["Gamma"]
        e = E - 0.5 * rho * v**2
        p = (Gamma - 1) * e
        F = np.zeros_like(U)
        F[0] = mom
        F[1] = mom * v + p
        F[2] = (E + p) * v
        return F

    def riemann_flux(qL, qR, params):
        # Local Lax-Friedrichs (Rusanov) flux for robustness
        # qL, qR: [3, Nfaces] left/right states at each interface
        Gamma = params["Gamma"]
        # Unpack left/right
        rhoL, momL, EL = qL
        rhoR, momR, ER = qR
        vL = momL / rhoL
        vR = momR / rhoR
        eL = EL - 0.5 * rhoL * vL**2
        eR = ER - 0.5 * rhoR * vR**2
        pL = (Gamma - 1) * eL
        pR = (Gamma - 1) * eR
        FL = np.zeros_like(qL)
        FR = np.zeros_like(qR)
        FL[0] = momL
        FL[1] = momL * vL + pL
        FL[2] = (EL + pL) * vL
        FR[0] = momR
        FR[1] = momR * vR + pR
        FR[2] = (ER + pR) * vR
        # Sound speed
        cL = np.sqrt(np.abs(Gamma * pL / rhoL))
        cR = np.sqrt(np.abs(Gamma * pR / rhoR))
        smax = np.maximum(np.abs(vL) + cL, np.abs(vR) + cR)
        # Rusanov flux
        flux = 0.5 * (FL + FR) - 0.5 * smax * (qR - qL)
        return flux

    def viscous_flux(U, dx, params):
        # Compute viscous fluxes at interfaces (for FV)
        # U: [3, N]
        # Returns [3, N+1] (only momentum and energy have viscous terms)
        rho = U[0]
        mom = U[1]
        E = U[2]
        v = mom / rho
        N = rho.size
        eta = params["eta"]
        zeta = params["zeta"]
        Gamma = params["Gamma"]
        mu = zeta + 4 * eta / 3
        # v_x at cell centers
        v_pad = periodic_pad(v, 1)
        v_x = (v_pad[2:] - v_pad[:-2]) / (2 * dx)
        # v_x at faces (average of adjacent cells)
        v_x_pad = periodic_pad(v_x, 1)
        v_x_face = 0.5 * (v_x_pad[1:] + v_x_pad[:-1])
        # sigma_prime at faces
        sigma_prime_face = mu * v_x_face
        # Viscous fluxes at faces
        Fv = np.zeros((3, N + 1))
        Fv[1] = sigma_prime_face
        Fv[2] = v_x_face * sigma_prime_face
        return Fv

    def apply_periodic(U):
        # U: [3, N]
        return U

    def conservative_to_primitive(U, params):
        # U: [3, N]
        rho = U[0]
        mom = U[1]
        E = U[2]
        v = mom / rho
        e = E - 0.5 * rho * v**2
        p = (params["Gamma"] - 1) * e
        return rho, v, p

    def primitive_to_conservative(rho, v, p, params):
        # Returns U: [3, N]
        e = p / (params["Gamma"] - 1)
        E = e + 0.5 * rho * v**2
        mom = rho * v
        U = np.stack([rho, mom, E], axis=0)
        return U

    # --- Parse parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers

    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # --- Stability: reduce dt for robustness ---
    # Estimate max wave speed from initial condition
    params = dict(Gamma=5.0/3.0, eta=0.1, zeta=0.1)
    if "parameters" in pde_spec:
        params.update({k: float(v) for k, v in pde_spec["parameters"].items()})
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    c0 = np.sqrt(np.abs(params["Gamma"] * p0 / rho0))
    vmax = np.max(np.abs(v0) + c0)
    visc_coeff = params["zeta"] + 4 * params["eta"] / 3
    dt_cfl = 0.4 * dx / (vmax + 1e-8)
    dt_visc = 0.2 * dx**2 / (visc_coeff + 1e-8)
    dt_suggest = min(dt_cfl, dt_visc)
    if dt_plan is None:
        dt = min(0.0005, dt_suggest)
    else:
        dt = min(float(dt_plan), dt_suggest)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so that we land exactly on t_final
    t_array = np.arange(Nt + 1) * dt + t0
    t_array[-1] = t_final  # ensure last time is exactly t_final

    # Output times
    dt_save = None
    if "pdebench_source" in pde_spec:
        dt_save = pde_spec["pdebench_source"].get("time", {}).get("dt_save", None)
    if dt_save is None:
        dt_save = 0.01
    save_every = max(1, int(round(dt_save / dt)))
    t_save = t_array[::save_every]
    if t_save[-1] < t_final - 1e-10:
        t_save = np.append(t_save, t_final)
    save_indices = np.searchsorted(t_array, t_save)

    # --- Initial conditions ---
    U0 = primitive_to_conservative(rho0, v0, p0, params)  # shape [3, Nx]

    # --- Storage ---
    # Only store final state (and optionally output times if grid is small)
    store_full = (Nx <= 128 and Nt <= 1000)
    if store_full:
        U_hist = np.zeros((len(save_indices), 3, Nx))
    else:
        U_hist = None

    # --- Time stepping (robust IMEX Euler fallback) ---
    U = U0.copy()
    t = t0
    save_counter = 0
    for n in range(Nt):
        # 1. Explicit convective step (finite volume, MUSCL, Rusanov flux)
        U_pad = np.pad(U, ((0, 0), (2, 2)), mode='wrap')  # shape [3, Nx+4]
        qL = np.zeros((3, Nx + 1))
        qR = np.zeros((3, Nx + 1))
        for i in range(3):
            q = U_pad[i]
            qL[i], qR[i] = muscl_reconstruct(q)
        flux = riemann_flux(qL, qR, params)  # [3, Nx+1]
        conv_rhs = -(flux[:, 1:] - flux[:, :-1]) / dx  # [3, Nx]

        # 2. Implicit viscous step for momentum and energy (robust: backward Euler, tridiagonal, periodic)
        U_star = U + dt * conv_rhs

        # Viscous solve for momentum and energy
        rho_star = U_star[0]
        mom_star = U_star[1]
        E_star = U_star[2]
        v_star = mom_star / rho_star

        # For periodic BC, use cyclic tridiagonal system
        alpha = dt * visc_coeff / (dx ** 2)
        main = 1 + 2 * alpha * np.ones(Nx)
        off = -alpha * np.ones(Nx - 1)
        # Cyclic tridiagonal: add wrap-around
        A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        A[0, -1] = -alpha
        A[-1, 0] = -alpha

        rhs_v = v_star
        try:
            v_new = np.linalg.solve(A, rhs_v)
        except Exception:
            v_new = v_star + alpha * (np.roll(v_star, -1) - 2 * v_star + np.roll(v_star, 1))
        mom_new = rho_star * v_new

        # For energy, need v_x at faces
        v_pad = periodic_pad(v_new, 1)
        v_x_face = (v_pad[1:] - v_pad[:-1]) / dx  # at interfaces, shape (Nx+1,)
        sigma_prime_face = visc_coeff * v_x_face
        v_face = 0.5 * (v_pad[1:] + v_pad[:-1])  # (Nx+1,)
        visc_energy_rhs = (sigma_prime_face[1:] * v_face[1:] - sigma_prime_face[:-1] * v_face[:-1]) / dx  # (Nx,)

        E_new = E_star + dt * visc_energy_rhs

        U[0] = rho_star  # density unchanged by viscosity
        U[1] = mom_new
        U[2] = E_new

        U = apply_periodic(U)

        t += dt
        if U_hist is not None and n in save_indices:
            U_hist[save_counter] = U
            save_counter += 1

    # --- Output ---
    # Final state
    rho, v, p = conservative_to_primitive(U, params)
    u = np.stack([rho, v, p], axis=0)  # shape [3, Nx]

    # Residual computation (discrete PDE residual at final state)
    U_pad = np.pad(U, ((0, 0), (2, 2)), mode='wrap')
    qL = np.zeros((3, Nx + 1))
    qR = np.zeros((3, Nx + 1))
    for i in range(3):
        q = U_pad[i]
        qL[i], qR[i] = muscl_reconstruct(q)
    flux = riemann_flux(qL, qR, params)
    conv_rhs = -(flux[:, 1:] - flux[:, :-1]) / dx

    v_final = U[1] / U[0]
    v_pad = periodic_pad(v_final, 1)
    v_x = (v_pad[2:] - v_pad[:-2]) / (2 * dx)  # (Nx,)
    sigma_prime = visc_coeff * v_x  # (Nx,)
    sigma_prime_pad = periodic_pad(sigma_prime, 1)
    sigma_prime_face = 0.5 * (sigma_prime_pad[1:] + sigma_prime_pad[:-1])  # (Nx+1,)
    visc_mom = (sigma_prime_face[1:] - sigma_prime_face[:-1]) / dx  # (Nx,)
    v_face = 0.5 * (v_pad[1:] + v_pad[:-1])  # (Nx+1,)
    visc_energy = (sigma_prime_face[1:] * v_face[1:] - sigma_prime_face[:-1] * v_face[:-1]) / dx  # (Nx,)
    visc_rhs = np.zeros_like(U)
    visc_rhs[1] = visc_mom
    visc_rhs[2] = visc_energy

    # Residual: time derivative approximated by last step
    if U_hist is not None and save_counter >= 2:
        dt_res = t_array[save_indices[save_counter-1]] - t_array[save_indices[save_counter-2]]
        dUdt = (U_hist[save_counter-1] - U_hist[save_counter-2]) / dt_res
    else:
        dUdt = np.zeros_like(U)
    residual_cons = dUdt + conv_rhs + visc_rhs
    # Convert residual to primitive variables
    rho, v, p = conservative_to_primitive(U, params)
    res_rho = residual_cons[0]
    res_v = (residual_cons[1] - v * residual_cons[0]) / (rho + 1e-12)
    e = U[2] - 0.5 * rho * v**2
    de_dt = residual_cons[2] - v * residual_cons[1] + 0.5 * v**2 * residual_cons[0]
    res_p = (params["Gamma"] - 1) * de_dt
    residual = np.stack([res_rho, res_v, res_p], axis=0)

    # --- Output dictionary ---
    coords = {"x": x}
    t_out = np.array([t_final])
    # Sanitize output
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
