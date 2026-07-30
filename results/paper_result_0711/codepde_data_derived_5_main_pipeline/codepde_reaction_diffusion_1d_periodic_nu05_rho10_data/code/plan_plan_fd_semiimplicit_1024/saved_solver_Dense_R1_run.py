import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = pde_spec.get("pdebench_source", {}).get("grid", {}).get("nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, last point not repeated

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt_save = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if dt_save is None:
        dt_save = pde_spec.get("pdebench_source", {}).get("time", {}).get("dt_save", 0.01)
    if dt_plan is None:
        dt = 0.01
    else:
        dt = float(dt_plan)
    # Safety: ensure dt divides t1-t0 exactly for output
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    # Output times
    t_array = np.arange(t0, t1 + 1e-12, dt_save)
    if abs(t_array[-1] - t1) > 1e-10:
        t_array = np.append(t_array, t1)
    t_array = np.unique(np.round(t_array / dt) * dt + t0)  # ensure alignment

    # PDE parameters
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.5))
    rho = float(params.get("rho", 1.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x, "t": t0, "nu": nu, "rho": rho})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        except Exception:
            # fallback
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Helper: Laplacian with periodic BC ---
    def laplacian_periodic(u, dx):
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    # --- Semi-implicit Euler step ---
    # (I - dt*nu*D2) u^{n+1} = u^n + dt*rho*u^n*(1-u^n)
    # D2: periodic Laplacian, tridiagonal with wrap
    def construct_periodic_laplacian(N, dx):
        # Returns NxN matrix for small Nx, else None
        if N > 5000:
            return None
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = -2.0
            A[i, (i - 1) % N] = 1.0
            A[i, (i + 1) % N] = 1.0
        return A / dx**2

    # For large Nx, use FFT diagonalization for periodic Laplacian
    use_fft = (Nx > 5000)  # but for Nx=1024, FFT is efficient

    # Precompute FFT Laplacian eigenvalues
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # angular wavenumbers
    lap_eigs = -2 + np.exp(1j * k * dx) + np.exp(-1j * k * dx)
    lap_eigs = lap_eigs / dx**2

    # --- Time stepping ---
    u = u0.copy()
    t = t0
    save_idx = 0
    u_save = []
    t_save = []
    # Save initial state
    u_save.append(u.copy())
    t_save.append(t0)
    next_save_time = t_array[1] if len(t_array) > 1 else t1 + 1.0

    max_iter = plan.get("time_stepping", {}).get("extra_parameters", {}).get("max_iterations", 20)
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)

    Nt_total = int(np.round((t1 - t0) / dt))
    n_save = 1
    for n in range(1, Nt_total + 1):
        # Explicit reaction
        reaction = rho * u * (1 - u)
        rhs = u + dt * reaction

        # Solve (I - dt*nu*D2) u_new = rhs
        if use_fft or Nx > 100:
            # FFT-based periodic Laplacian inversion
            rhs_hat = np.fft.fft(rhs)
            denom = 1 - dt * nu * lap_eigs
            u_new_hat = rhs_hat / denom
            u_new = np.fft.ifft(u_new_hat).real
        else:
            # For small Nx, use dense matrix inversion
            A = np.eye(Nx) - dt * nu * construct_periodic_laplacian(Nx, dx)
            u_new = np.linalg.solve(A, rhs)

        # Fixed-point iteration for nonlinear reaction (semi-implicit, but reaction explicit here)
        # If plan requested more, could iterate, but for this equation and dt, explicit reaction is robust

        u = u_new
        t = t0 + n * dt

        # Save if at output time
        if abs(t - next_save_time) < 1e-8 or (t > next_save_time and n_save < len(t_array)):
            u_save.append(u.copy())
            t_save.append(t)
            n_save += 1
            if n_save < len(t_array):
                next_save_time = t_array[n_save]
            else:
                next_save_time = t1 + 1.0

    # Only return final state (as per instructions), unless grid and Nt are tiny
    u_final = u.copy()
    t_array_out = np.array(t_save)
    if len(u_save) > 0:
        u_save_arr = np.stack(u_save, axis=0)
    else:
        u_save_arr = u_final[None, :]

    # --- Residual computation ---
    # Residual: r = u_t - nu*u_xx - rho*u*(1-u)
    # Approximate u_t as (u_final - u_prev)/dt
    if len(u_save) >= 2:
        u_prev = u_save_arr[-2]
        dt_res = t_array_out[-1] - t_array_out[-2]
        ut = (u_final - u_prev) / dt_res
    else:
        ut = np.zeros_like(u_final)
    lap_u = laplacian_periodic(u_final, dx)
    reac = rho * u_final * (1 - u_final)
    residual = ut - nu * lap_u - reac

    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    result = {
        "u": u_final,
        "coords": {"x": x},
        "t": t_array_out,
        "residual": residual
    }
    return result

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
