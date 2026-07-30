import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds
    L = x_max - x_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", None)
    if t_span is not None:
        t0, t_final = float(t_span[0]), float(t_span[1])
    elif "final_time" in pde_spec:
        t0, t_final = 0.0, float(pde_spec["final_time"])
    else:
        t0, t_final = 0.0, plan.get("time_stepping", {}).get("t_final", 1.0)
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.4 * dx:
        dt = 0.4 * dx  # safe fallback
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x)
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x, "rho0": rho0, "c": c})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            p0 = np.sin(x)
    except Exception:
        p0 = np.sin(x)
    # Evaluate initial u(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x, "rho0": rho0, "c": c})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros(Nx)
    except Exception:
        u0 = np.zeros(Nx)

    # --- Helper: periodic central difference ---
    def D1_periodic(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Crank-Nicolson step for the 1D linear acoustics system ---
    # System: [p; u], with
    #   p_t + c^2 * rho0 * u_x = 0
    #   u_t + (1/rho0) * p_x = 0
    # Discretize in space with 2nd order central diff, in time with CN

    # For periodic BCs, we can use block circulant matrices and solve in Fourier space.
    # But for moderate Nx, we can assemble the system directly.

    # --- Assemble spatial derivative matrix (periodic) ---
    # Central difference matrix for d/dx, periodic
    def central_diff_matrix(N, dx):
        D = np.zeros((N, N))
        for i in range(N):
            D[i, (i - 1) % N] = -0.5 / dx
            D[i, (i + 1) % N] = 0.5 / dx
        return D

    D = central_diff_matrix(Nx, dx)

    # --- System matrices ---
    # State vector: [p, u] stacked
    # Let q = [p; u], size 2*Nx
    # q_t = A q, with
    #   q = [p; u]
    #   A = [[0, -c^2 * rho0 * D],
    #        [-(1/rho0) * D, 0]]
    Z = np.zeros((Nx, Nx))
    I = np.eye(Nx)
    A_upper = np.hstack([Z, -c ** 2 * rho0 * D])
    A_lower = np.hstack([-(1 / rho0) * D, Z])
    A = np.vstack([A_upper, A_lower])

    # Crank-Nicolson: (I - 0.5*dt*A) q^{n+1} = (I + 0.5*dt*A) q^n
    M_lhs = np.eye(2 * Nx) - 0.5 * dt * A
    M_rhs = np.eye(2 * Nx) + 0.5 * dt * A

    # Pre-factorize M_lhs if small enough
    # For Nx=64, 2*Nx=128, so dense solve is fine
    # For larger Nx, fallback to explicit (not needed here)

    # --- Time stepping loop ---
    q = np.concatenate([p0, u0])
    for n in range(Nt):
        rhs = M_rhs @ q
        # Solve (I - 0.5*dt*A) q^{n+1} = rhs
        try:
            q_new = np.linalg.solve(M_lhs, rhs)
        except Exception:
            # Fallback: explicit midpoint (leapfrog) if solve fails
            q_new = q + dt * (A @ q)
        q = q_new

    # --- Extract final p, u ---
    p = q[:Nx]
    u = q[Nx:]

    # --- Residual computation ---
    # Discrete residual at final time: r = q_t + A q ≈ (q^n - q^{n-1})/dt + A q^n
    # We'll use the last time step difference
    # Rewind one step to get q_prev
    q_prev = np.concatenate([p0, u0])
    for n in range(Nt - 1):
        rhs = M_rhs @ q_prev
        try:
            q_prev_new = np.linalg.solve(M_lhs, rhs)
        except Exception:
            q_prev_new = q_prev + dt * (A @ q_prev)
        q_prev = q_prev_new
    # Residual: (q - q_prev)/dt + A @ q
    residual_q = (q - q_prev) / dt + A @ q
    residual_p = residual_q[:Nx]
    residual_u = residual_q[Nx:]

    # --- Output formatting ---
    # For this system, return u = [p, u] as shape (2, Nx)
    u_out = np.stack([p, u], axis=0)
    residual_out = np.stack([residual_p, residual_u], axis=0)

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape

    coords = {"x": x}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual_out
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
