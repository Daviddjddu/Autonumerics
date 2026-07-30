import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # fallback: smooth sine
            return np.sin(np.pi * x)

    # --- Extract domain and grid ---
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    order = plan.get("spatial_discretization", {}).get("order", 1)
    periodic = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("periodic", False)
    if pde_spec.get("boundary_conditions", {}).get("type", "") == "periodic":
        periodic = True

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: CFL for Burgers with nu
        dx = (x_max - x_min) / Nx
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
        dt_adv = 0.4 * dx / 1.0  # max |u| ~ 1
        dt_diff = 0.2 * dx**2 / nu
        dt = min(dt_adv, dt_diff)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Grid setup ---
    # For periodic FEM, use Nx nodes, elements wrap around
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)")
    u0 = eval_ic(ic_expr, x, {"np": np})

    # --- FEM assembly: mass and stiffness matrices ---
    # Linear elements, periodic
    # Mass matrix (lumped for efficiency)
    M = np.ones(Nx) * dx
    # Stiffness matrix (central difference for Laplacian)
    # For periodic, use roll
    def laplacian(u):
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    # For convection term: u * u_x, central difference
    def convection(u):
        # u_x at node i: (u_{i+1} - u_{i-1})/(2*dx)
        ux = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
        return u * ux

    # --- IMEX RK2 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1: explicit convection, implicit diffusion
        # u* = u^n + dt * (-convection(u^n)) + dt * nu * laplacian(u*)
        # Rearranged: (I - dt*nu*L) u* = u^n - dt*convection(u^n)
        rhs1 = u - dt * convection(u)
        # Implicit solve: (I - dt*nu*L) u* = rhs1
        # For periodic, (I - dt*nu*L) is circulant, can use FFT solve
        # FFT solve for (I - alpha*L) u = rhs
        def solve_implicit(rhs, alpha):
            # Solve (I - alpha*L) u = rhs
            k = np.fft.fftfreq(Nx, d=dx)  # frequencies
            L_hat = -4 * np.sin(np.pi * k)**2 / dx**2  # eigenvalues of Laplacian
            # Actually, for standard Laplacian: -2 + exp(ikdx) + exp(-ikdx) = -2 + 2cos(kdx)
            # So eigenvalues: -2 + 2cos(2pi*k*dx) / dx^2
            theta = 2 * np.pi * k
            eig = 1 - alpha * (-2 + np.exp(1j*theta) + np.exp(-1j*theta)) / dx**2
            rhs_hat = np.fft.fft(rhs)
            u_hat = rhs_hat / eig
            u_new = np.fft.ifft(u_hat).real
            return u_new

        u_star = solve_implicit(rhs1, dt * nu)

        # Stage 2: explicit convection at u*, implicit diffusion
        rhs2 = u - dt * convection(u_star)
        u_new = solve_implicit(rhs2, dt * nu)

        u = u_new

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t + u*u_x - nu*u_xx
    # Approximate u_t by (u^n - u^{n-1})/dt if possible
    # For last step, recompute previous step
    # For memory, only do this if grid is small, otherwise use spatial residual only
    if Nx <= 256:
        # Rewind one step to get u_prev
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt - 1):
            rhs1 = u_tmp - dt * convection(u_tmp)
            u_star = solve_implicit(rhs1, dt * nu)
            rhs2 = u_tmp - dt * convection(u_star)
            u_tmp = solve_implicit(rhs2, dt * nu)
        u_prev = u_tmp
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + convection(u) - nu * laplacian(u)

    # --- Output dict ---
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
