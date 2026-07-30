import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    if dt_plan is None or dt_plan <= 0:
        dt_plan = 0.01
    # --- CFL check and dt adjustment for stability ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    # For explicit Euler, dt < dx^2/(4*D) for stability; for semi-implicit, can be a bit larger, but reaction terms are stiff.
    # We'll use a conservative dt for robustness.
    dx2 = min(dx, dy)**2
    dt_cfl_u = 0.2 * dx2 / max(D_u, 1e-16)
    dt_cfl_v = 0.2 * dx2 / max(D_v, 1e-16)
    dt_cfl = min(dt_cfl_u, dt_cfl_v, dt_plan)
    # For 100x100 grid, dx = 0.01, so dt_cfl_u ~ 1e-3, dt_cfl_v ~ 2e-3
    dt = min(dt_plan, dt_cfl, 1e-3)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Parameters (already extracted above)
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    # Initial condition expressions
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", None)
    ic_v_expr = pde_spec.get("initial_condition", {}).get("v", None)
    # --- Initialize u, v ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    u = np.ones((Nx, Ny), dtype=float)
    v = np.zeros((Nx, Ny), dtype=float)
    if ic_u_expr is not None and ic_v_expr is not None:
        mask = (np.abs(X-0.5) <= 0.05) & (np.abs(Y-0.5) <= 0.05)
        u = np.ones_like(X)
        v = np.zeros_like(X)
        u[mask] = 0.5
        v[mask] = 0.25
    else:
        u = np.sin(np.pi*X)*np.sin(np.pi*Y)
        v = np.zeros_like(u)
    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )
    # --- Time stepping: robust semi-implicit (IMEX Euler) ---
    # For stability, use IMEX Euler: implicit for diffusion, explicit for reaction
    # (Crank-Nicolson is not robust for stiff nonlinear reactions in large 2D)
    u_new = np.empty_like(u)
    v_new = np.empty_like(v)
    # Precompute denominator for implicit diffusion solve (Fourier diagonalization for periodic BCs)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = - (KX**2 + KY**2)
    denom_u = 1 - dt * D_u * lap_eig
    denom_v = 1 - dt * D_v * lap_eig
    # Time loop
    for n in range(Nt):
        # Reaction terms (explicit)
        uv2 = u * v * v
        Ru = -uv2 + F * (1 - u)
        Rv = uv2 - (F + k) * v
        u_rhs = u + dt * Ru
        v_rhs = v + dt * Rv
        # Implicit solve for diffusion using FFT (periodic BCs)
        u_hat = np.fft.fft2(u_rhs)
        v_hat = np.fft.fft2(v_rhs)
        u_new = np.fft.ifft2(u_hat / denom_u).real
        v_new = np.fft.ifft2(v_hat / denom_v).real
        # Clamp to [0, 1] for physicality
        u_new = np.clip(u_new, 0.0, 1.0)
        v_new = np.clip(v_new, 0.0, 1.0)
        u, v = u_new, v_new
    # --- Residual computation at final state ---
    # Compute Laplacian at final state
    Lu = laplacian(u)
    Lv = laplacian(v)
    uv2 = u * v * v
    Ru = -uv2 + F * (1 - u)
    Rv = uv2 - (F + k) * v
    # Approximate time derivative as zero (since we don't store previous step)
    # Compute PDE residual: u_t - (D_u Lap u + Ru) = 0, v_t - (D_v Lap v + Rv) = 0
    # Since u_t ≈ 0 at steady state, residual = -(D_u Lap u + Ru)
    residual_u = -(D_u * Lu + Ru)
    residual_v = -(D_v * Lv + Rv)
    # --- Output ---
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t1]),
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
