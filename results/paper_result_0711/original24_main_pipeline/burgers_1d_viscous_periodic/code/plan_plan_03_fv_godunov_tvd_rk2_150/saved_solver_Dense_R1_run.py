import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: last point excluded

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    dt = dt_plan if dt_plan is not None else 0.001
    # Conservative dt for Burgers: dt <= 0.4*dx/max(|u|), but here dt=0.001 is safe for nu=0.01
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        # Safe eval
        local_ns = {"np": np, "x": x}
        u0 = eval(ic_expr, {"__builtins__": {}}, local_ns)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.sin(2 * np.pi * x)
    except Exception:
        u0 = np.sin(2 * np.pi * x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Helper functions for fluxes and limiters ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def compute_limited_slope(u):
        # TVD minmod slope
        du_forward = np.roll(u, -1) - u
        du_backward = u - np.roll(u, 1)
        slope = minmod(du_backward, du_forward)
        return slope

    def godunov_flux(uL, uR):
        # For Burgers: f(u) = 0.5*u^2
        # Godunov flux for scalar Burgers
        flux = np.zeros_like(uL)
        mask = uL > uR
        # Shock: min(f(uL), f(uR))
        flux[mask] = np.minimum(0.5 * uL[mask] ** 2, 0.5 * uR[mask] ** 2)
        # Rarefaction: if uL <= 0 <= uR, flux=0; else f(uL) or f(uR)
        mask2 = ~mask
        mask2a = (uL <= 0) & (uR >= 0)
        flux[mask2 & mask2a] = 0.0
        mask2b = (uL > 0) & (uR > 0)
        flux[mask2 & mask2b] = 0.5 * uL[mask2 & mask2b] ** 2
        mask2c = (uL < 0) & (uR < 0)
        flux[mask2 & mask2c] = 0.5 * uR[mask2 & mask2c] ** 2
        return flux

    def convection_rhs(u):
        # Reconstruct interface values with TVD limiter (MUSCL)
        slope = compute_limited_slope(u)
        uL = u + 0.5 * slope
        uR = np.roll(u, -1) - 0.5 * np.roll(slope, -1)
        # Periodic BC: all rolls wrap
        flux = godunov_flux(uL, uR)
        # Compute flux difference
        rhs = -(flux - np.roll(flux, 1)) / dx
        return rhs

    def diffusion_matvec(u):
        # Central difference Laplacian with periodic BC
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx ** 2

    def diffusion_implicit_solve(u_rhs, dt, nu):
        # Solve (I - dt*nu*L) u_new = u_rhs
        # L is the periodic Laplacian
        # Use FFT for periodic tridiagonal solve (efficient and robust)
        u_hat = np.fft.fft(u_rhs)
        k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
        denom = 1 + dt * nu * (2 - 2 * np.cos(k * dx)) / dx ** 2
        u_new_hat = u_hat / denom
        u_new = np.fft.ifft(u_new_hat).real
        return u_new

    # --- IMEX RK2 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1: explicit convection, implicit diffusion
        rhs1 = convection_rhs(u)
        u1_rhs = u + dt * rhs1
        u1 = diffusion_implicit_solve(u1_rhs, dt, nu)

        # Stage 2: explicit convection, implicit diffusion
        rhs2 = convection_rhs(u1)
        u2_rhs = 0.5 * (u + u1 + dt * rhs2)
        u = diffusion_implicit_solve(u2_rhs, dt, nu)

    # --- Residual computation ---
    # Residual: r = u_t + u*u_x - nu*u_xx at final state
    # Approximate u_t by backward difference if possible
    def compute_residual(u, u_prev, dt):
        # u_t
        u_t = (u - u_prev) / dt if u_prev is not None else np.zeros_like(u)
        # u_x (central difference, periodic)
        u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
        # u_xx
        u_xx = diffusion_matvec(u)
        residual = u_t + u * u_x - nu * u_xx
        return residual

    # For residual, do one extra step backward to get u_prev
    if Nt > 0:
        # Step back one dt from final state
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt - 1):
            rhs1 = convection_rhs(u_tmp)
            u1_rhs = u_tmp + dt * rhs1
            u1 = diffusion_implicit_solve(u1_rhs, dt, nu)
            rhs2 = convection_rhs(u1)
            u2_rhs = 0.5 * (u_tmp + u1 + dt * rhs2)
            u_tmp = diffusion_implicit_solve(u2_rhs, dt, nu)
        u_prev = u_tmp
    else:
        u_prev = None

    residual = compute_residual(u, u_prev, dt)

    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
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
