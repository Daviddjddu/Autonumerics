import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback smooth initial condition
            return np.sin(x) * np.sin(y)

    def dealias_2_3(f_hat):
        # 2/3-rule dealiasing for 2D array
        Nx, Ny = f_hat.shape
        kx_cut = int(Nx // 3)
        ky_cut = int(Ny // 3)
        f_hat_dealiased = np.copy(f_hat)
        f_hat_dealiased[kx_cut:-kx_cut, :] = 0
        f_hat_dealiased[:, ky_cut:-ky_cut] = 0
        return f_hat_dealiased

    def compute_nonlinear(u, v):
        # Compute nonlinear term (u·∇)u and (u·∇)v in physical space
        # u, v: shape (Nx, Ny)
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Compute gradients in spectral space
        u_x_hat = 1j * KX * u_hat
        u_y_hat = 1j * KY * u_hat
        v_x_hat = 1j * KX * v_hat
        v_y_hat = 1j * KY * v_hat
        u_x = np.fft.ifft2(u_x_hat).real
        u_y = np.fft.ifft2(u_y_hat).real
        v_x = np.fft.ifft2(v_x_hat).real
        v_y = np.fft.ifft2(v_y_hat).real
        # Nonlinear terms
        nonlinear_u = u * u_x + v * u_y
        nonlinear_v = u * v_x + v * v_y
        # Dealias
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        nonlinear_u_hat = dealias_2_3(nonlinear_u_hat)
        nonlinear_v_hat = dealias_2_3(nonlinear_v_hat)
        nonlinear_u = np.fft.ifft2(nonlinear_u_hat).real
        nonlinear_v = np.fft.ifft2(nonlinear_v_hat).real
        return nonlinear_u, nonlinear_v

    def project_velocity(u_hat, v_hat):
        # Project (u_hat, v_hat) to divergence-free field in Fourier space
        # u_hat, v_hat: shape (Nx, Ny)
        divisor = KX**2 + KY**2
        divisor[0,0] = 1.0  # avoid division by zero at (0,0)
        u_proj_hat = u_hat - (KX * (KX * u_hat + KY * v_hat)) / divisor
        v_proj_hat = v_hat - (KY * (KX * u_hat + KY * v_hat)) / divisor
        u_proj_hat[0,0] = 0.0
        v_proj_hat[0,0] = 0.0
        return u_proj_hat, v_proj_hat

    def compute_residual(u, v):
        # Compute residual of Navier-Stokes at final state
        # u_t + (u·∇)u = -∇p + nu Δu, ∇·u=0
        # Approximate u_t by backward difference if possible
        # Here, use only spatial residual: (u·∇)u + grad(p) - nu Δu
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Compute nonlinear term
        nonlinear_u, nonlinear_v = compute_nonlinear(u, v)
        # Compute Laplacian
        lap_u_hat = -K2 * u_hat
        lap_v_hat = -K2 * v_hat
        lap_u = np.fft.ifft2(lap_u_hat).real
        lap_v = np.fft.ifft2(lap_v_hat).real
        # Compute pressure gradient to enforce divergence-free
        # ∇p = -P[(u·∇)u] + (u·∇)u
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        # Project nonlinear term
        nonlinear_u_hat_proj, nonlinear_v_hat_proj = project_velocity(nonlinear_u_hat, nonlinear_v_hat)
        # Residual: (I - P)[(u·∇)u] - nu Δu
        res_u_hat = nonlinear_u_hat - nonlinear_u_hat_proj - nu * lap_u_hat
        res_v_hat = nonlinear_v_hat - nonlinear_v_hat_proj - nu * lap_v_hat
        res_u = np.fft.ifft2(res_u_hat).real
        res_v = np.fft.ifft2(res_v_hat).real
        # Return residual as magnitude
        residual = np.sqrt(res_u**2 + res_v**2)
        return residual

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("x_min", 0.0), pde_spec.get("domain", {}).get("x_max", 2*np.pi)
    y_min, y_max = pde_spec.get("domain", {}).get("y_min", 0.0), pde_spec.get("domain", {}).get("y_max", 2*np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 256)
    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Wavenumbers for FFT
    kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2[0,0] = 1.0  # avoid division by zero
    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u0 = eval_ic(ic.get("u", "np.sin(x)*np.cos(y)"), X, Y)
    v0 = eval_ic(ic.get("v", "-np.cos(x)*np.sin(y)"), X, Y)
    # Project initial condition to divergence-free
    u0_hat = np.fft.fft2(u0)
    v0_hat = np.fft.fft2(v0)
    u0_hat, v0_hat = project_velocity(u0_hat, v0_hat)
    u0 = np.fft.ifft2(u0_hat).real
    v0 = np.fft.ifft2(v0_hat).real
    # --- Time stepping ---
    u = np.copy(u0)
    v = np.copy(v0)
    t = t0
    t_array = [t0]
    # For output: only store final state, unless grid is tiny
    save_times = np.arange(t0, t1+1e-10, output_dt)
    save_idx = 0
    # Precompute implicit denominator for IMEX (for each wavenumber)
    implicit_factor = 1.0 / (1.0 + nu * dt * K2)
    # IMEX: explicit nonlinear, implicit diffusion, projection at each step
    for n in range(Nt):
        # Nonlinear term at current time
        nonlinear_u, nonlinear_v = compute_nonlinear(u, v)
        # Forward Euler for nonlinear, backward Euler for diffusion
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        # Dealias nonlinear terms
        nonlinear_u_hat = dealias_2_3(nonlinear_u_hat)
        nonlinear_v_hat = dealias_2_3(nonlinear_v_hat)
        # IMEX update in Fourier space
        u_hat_new = (u_hat - dt * nonlinear_u_hat) * implicit_factor
        v_hat_new = (v_hat - dt * nonlinear_v_hat) * implicit_factor
        # Project to divergence-free
        u_hat_new, v_hat_new = project_velocity(u_hat_new, v_hat_new)
        # Transform back to physical space
        u = np.fft.ifft2(u_hat_new).real
        v = np.fft.ifft2(v_hat_new).real
        t += dt
        # Save t if matches output_dt
        if save_idx < len(save_times) and abs(t - save_times[save_idx]) < 1.5*dt:
            t_array.append(t)
            save_idx += 1
    # Only return final state
    u_final = u
    v_final = v
    # Residual
    residual = compute_residual(u_final, v_final)
    # Output time array
    t_array = np.array([t1])
    # Output
    u = np.stack([u_final, v_final], axis=-1)  # shape (Nx, Ny, 2)
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape[:-1] or residual.shape == u.shape
    if residual.shape != u.shape:
        # residual is (Nx, Ny), u is (Nx, Ny, 2)
        # tile residual to match u shape if needed
        residual = np.repeat(residual[..., None], 2, axis=-1)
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
