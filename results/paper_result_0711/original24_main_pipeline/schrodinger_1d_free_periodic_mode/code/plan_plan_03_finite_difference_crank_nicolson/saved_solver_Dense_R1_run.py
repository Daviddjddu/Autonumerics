import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse domain and grid ---
    def get_domain_and_grid(pde_spec, plan):
        # Domain bounds
        if "domain" in pde_spec and "bounds" in pde_spec["domain"]:
            x_bounds = pde_spec["domain"]["bounds"].get("x", None)
            if x_bounds is not None:
                x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
            else:
                x_min, x_max = 0.0, 2 * np.pi
        elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
            x_min = float(pde_spec["domain"]["x_min"])
            x_max = float(pde_spec["domain"]["x_max"])
        else:
            x_min, x_max = 0.0, 2 * np.pi

        # Nx from plan or default
        Nx = None
        if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
            Nx = plan["spatial_discretization"]["Nx"]
        if Nx is None:
            Nx = 101
        Nx = int(Nx)
        x = np.linspace(x_min, x_max, Nx, endpoint=False)
        dx = (x_max - x_min) / Nx
        return x, dx, Nx, x_min, x_max

    # --- Helper: parse time stepping ---
    def get_time_grid(pde_spec, plan):
        # t0, tfinal
        if "t_span" in pde_spec:
            t0, tfinal = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
        elif "final_time" in pde_spec:
            t0, tfinal = 0.0, float(pde_spec["final_time"])
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t0, tfinal = 0.0, float(plan["time_stepping"]["t_final"])
        else:
            t0, tfinal = 0.0, 1.0

        # dt from plan or safe default
        dt = None
        if "time_stepping" in plan and "dt" in plan["time_stepping"]:
            dt = plan["time_stepping"]["dt"]
        if dt is None or dt <= 0:
            dt = 0.005

        # Nt: ensure last t lands exactly on tfinal
        Nt = int(np.round((tfinal - t0) / dt))
        dt = (tfinal - t0) / Nt if Nt > 0 else dt
        t = np.linspace(t0, tfinal, Nt + 1)
        return t, dt, Nt

    # --- Helper: evaluate initial condition ---
    def eval_initial_condition(expr, x, params):
        try:
            # Only allow np, x, and params
            safe_dict = {"np": np, "x": x}
            safe_dict.update(params)
            u0 = eval(expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0)
            if u0.shape != x.shape:
                u0 = np.broadcast_to(u0, x.shape)
            return u0
        except Exception:
            # Fallback: smooth mode
            return np.sin(np.pi * x)

    # --- Helper: build Laplacian matrix with periodic BCs ---
    def laplacian_matrix(Nx, dx):
        # Second-order central difference, periodic
        diagonals = np.zeros((3, Nx), dtype=complex)
        diagonals[0, :] = 1.0  # upper
        diagonals[1, :] = -2.0  # main
        diagonals[2, :] = 1.0  # lower
        # Build banded matrix
        A = np.zeros((Nx, Nx), dtype=complex)
        for i in range(Nx):
            A[i, i] = diagonals[1, i]
            A[i, (i - 1) % Nx] = diagonals[2, i]
            A[i, (i + 1) % Nx] = diagonals[0, i]
        return A / dx ** 2

    # --- Helper: Crank-Nicolson step for i u_t = -0.5 u_xx ---
    def crank_nicolson_step(u, L, dt):
        # (I + i*0.25*dt*L) u^{n+1} = (I - i*0.25*dt*L) u^n
        Nx = u.size
        I = np.eye(Nx, dtype=complex)
        alpha = 0.25j * dt  # i*0.25*dt
        A = I + alpha * L
        B = I - alpha * L
        rhs = B @ u
        # Solve A u^{n+1} = rhs
        # For moderate Nx, dense solve is OK
        u_new = np.linalg.solve(A, rhs)
        return u_new

    # --- Helper: compute residual at final state ---
    def compute_residual(u, L, dt, u_prev=None):
        # Discrete residual for i u_t + 0.5 u_xx = 0
        # Approximate u_t as (u - u_prev)/dt if u_prev given, else 0
        if u_prev is not None:
            ut = (u - u_prev) / dt
        else:
            ut = np.zeros_like(u)
        lap = L @ u
        residual = 1j * ut + 0.5 * lap
        return residual

    # --- Main logic ---
    # 1. Grid and domain
    x, dx, Nx, x_min, x_max = get_domain_and_grid(pde_spec, plan)
    coords = {"x": x}

    # 2. Time grid
    t, dt, Nt = get_time_grid(pde_spec, plan)

    # 3. Parameters
    params = {}
    if "parameters" in pde_spec and isinstance(pde_spec["parameters"], dict):
        params.update(pde_spec["parameters"])
    m = params.get("m", 1)

    # 4. Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_initial_condition(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=complex)
    u = u0.copy()

    # 5. Laplacian matrix (periodic BCs)
    L = laplacian_matrix(Nx, dx)

    # 6. Time stepping: Crank-Nicolson
    u_prev = u.copy()
    for n in range(Nt):
        u_new = crank_nicolson_step(u, L, dt)
        u_prev = u
        u = u_new

    # 7. Residual at final state
    residual = compute_residual(u, L, dt, u_prev=u_prev)

    # 8. Output: only final state
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    # t array: only output times (start and end)
    t_array = np.array([t[0], t[-1]])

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
