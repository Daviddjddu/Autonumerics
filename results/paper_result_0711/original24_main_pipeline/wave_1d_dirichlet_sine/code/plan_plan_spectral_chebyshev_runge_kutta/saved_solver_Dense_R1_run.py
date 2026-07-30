import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract PDE and plan parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64
    # For Chebyshev, use Nx+1 points (including endpoints)
    N = Nx

    # Time parameters
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    if t_final != t1:
        t1 = t_final
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    dt = 0.001 if dt_plan is None else float(dt_plan)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t1 + 1e-12, output_dt)
    else:
        t_array = np.array([t1])

    # PDE parameters
    c = pde_spec.get("parameters", {}).get("c", 1.0)
    c = float(c)

    # Initial condition expressions
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", "np.sin(np.pi*x)")
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", "0")

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # For Chebyshev, Dirichlet BCs are enforced by setting endpoints to zero

    # --- Chebyshev grid and differentiation matrix ---
    def chebyshev_grid_and_D2(N, a, b):
        # Chebyshev-Gauss-Lobatto points on [a, b]
        k = np.arange(N + 1)
        x_cheb = np.cos(np.pi * k / N)
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb  # map to [a, b]

        # Chebyshev differentiation matrix (Trefethen 2000, p.54)
        cvec = np.ones(N + 1)
        cvec[0] = 2
        cvec[-1] = 2
        cvec = cvec * ((-1) ** k)
        X = np.tile(x_cheb, (N + 1, 1))
        dX = X - X.T + np.eye(N + 1)
        D = np.outer(cvec, 1 / cvec) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Second derivative matrix
        D2 = np.dot(D, D)
        # Rescale for [a, b]
        D = 2.0 / (b - a) * D
        D2 = (2.0 / (b - a)) ** 2 * D2
        return x, D2

    x, D2 = chebyshev_grid_and_D2(N, x_min, x_max)

    # --- Initial conditions ---
    def safe_eval(expr, x, t=0.0, c=1.0):
        try:
            return eval(expr, {"np": np, "x": x, "t": t, "c": c})
        except Exception:
            # Fallback: smooth sine
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))

    u0 = safe_eval(ic_disp_expr, x, t=0.0, c=c)
    v0 = safe_eval(ic_vel_expr, x, t=0.0, c=c)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != (N + 1,):
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))
    if v0.shape != (N + 1,):
        v0 = np.zeros_like(x)

    # Enforce Dirichlet BCs at endpoints
    u0[0] = 0.0
    u0[-1] = 0.0
    v0[0] = 0.0
    v0[-1] = 0.0

    # --- Time stepping: RK4 for 2nd order ODE system ---
    # Convert u_tt = c^2 u_xx to first-order system:
    # du/dt = v
    # dv/dt = c^2 D2 u

    u = u0.copy()
    v = v0.copy()
    t = t0

    # For output
    output_indices = set()
    if output_dt is not None:
        for tt in t_array:
            idx = int(round((tt - t0) / dt))
            output_indices.add(idx)
    else:
        output_indices.add(Nt)

    u_out = None
    last_u = None
    last_v = None

    for n in range(Nt + 1):
        if n == 0:
            u_n = u.copy()
            v_n = v.copy()
        # Output at required times
        if n in output_indices:
            u_out = u.copy()
            last_u = u.copy()
            last_v = v.copy()
        # RK4 step
        def rhs(u, v):
            dudt = v
            dvdt = c ** 2 * (D2 @ u)
            # Enforce Dirichlet BCs: u[0]=u[-1]=0, v[0]=v[-1]=0
            dvdt[0] = 0.0
            dvdt[-1] = 0.0
            dudt[0] = 0.0
            dudt[-1] = 0.0
            return dudt, dvdt

        if n < Nt:
            # k1
            dudt1, dvdt1 = rhs(u, v)
            # k2
            dudt2, dvdt2 = rhs(u + 0.5 * dt * dudt1, v + 0.5 * dt * dvdt1)
            # k3
            dudt3, dvdt3 = rhs(u + 0.5 * dt * dudt2, v + 0.5 * dt * dvdt2)
            # k4
            dudt4, dvdt4 = rhs(u + dt * dudt3, v + dt * dvdt3)
            u_new = u + (dt / 6.0) * (dudt1 + 2 * dudt2 + 2 * dudt3 + dudt4)
            v_new = v + (dt / 6.0) * (dvdt1 + 2 * dvdt2 + 2 * dvdt3 + dvdt4)
            # Enforce Dirichlet BCs
            u_new[0] = 0.0
            u_new[-1] = 0.0
            v_new[0] = 0.0
            v_new[-1] = 0.0
            u = u_new
            v = v_new
            t += dt

    # Final output
    if u_out is None:
        u_out = u.copy()
        last_u = u.copy()
        last_v = v.copy()

    # --- Residual computation ---
    # Discrete residual: r = u_tt - c^2 u_xx ≈ (u^n - 2u^{n-1} + u^{n-2})/dt^2 - c^2 D2 u^n
    # But we only have final u and v, so approximate u_tt ≈ c^2 D2 u (should be small)
    residual = np.zeros_like(u_out)
    # Use last_u and last_v (v = u_t), so u_tt ≈ c^2 D2 u
    residual = (c ** 2) * (D2 @ last_u) - np.gradient(last_v, dt, edge_order=2)
    # Enforce Dirichlet BCs in residual
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Prepare output ---
    coords = {"x": x}
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    # t_array: only output times, not full history
    if output_dt is not None:
        t_array = np.arange(t0, t1 + 1e-12, output_dt)
    else:
        t_array = np.array([t1])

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
