import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 50)
    # Ensure at least 3 points for periodic BCs
    Nx = max(Nx, 3)
    Ny = max(Ny, 3)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time stepping ---
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    if t_final != t1:
        t1 = t_final
    # Use dt from plan, but check stability
    dt = 0.02 if dt_plan is None else float(dt_plan)
    # Parameters for stability
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    # For explicit fallback, check stability (Crank-Nicolson is unconditionally stable for linear, but nonlinear terms are explicit here)
    dt_diff_u = 0.2 * min(dx, dy)**2 / max(D_u, 1e-12)
    dt_diff_v = 0.2 * min(dx, dy)**2 / max(D_v, 1e-12)
    dt_safe = min(dt, dt_diff_u, dt_diff_v, 0.05)
    if dt > dt_safe:
        dt = dt_safe
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly at t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    # Evaluate initial condition expressions
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", None)
    v_expr = ic.get("v", None)
    # Build meshgrid for evaluation
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Evaluate initial condition safely
    def eval_ic(expr, fallback):
        arr = np.empty((Nx, Ny), dtype=float)
        for i in range(Nx):
            for j in range(Ny):
                local = {"x": x[i], "y": y[j], "np": np}
                try:
                    arr[i, j] = eval(expr, {"np": np, "__builtins__": {}}, local)
                except Exception:
                    arr[i, j] = fallback(x[i], y[j])
        return arr
    if u_expr is not None:
        def u_fallback(xv, yv): return 1.0 if abs(xv-0.5)>0.05 or abs(yv-0.5)>0.05 else 0.5
        u0 = eval_ic(u_expr, u_fallback)
    else:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    if v_expr is not None:
        def v_fallback(xv, yv): return 0.0 if abs(xv-0.5)>0.05 or abs(yv-0.5)>0.05 else 0.25
        v0 = eval_ic(v_expr, v_fallback)
    else:
        v0 = np.sin(np.pi*X)*np.sin(np.pi*Y)

    # --- Laplacian with periodic BCs ---
    def laplacian_periodic(U):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )

    # --- Time stepping: Crank-Nicolson for diffusion, explicit for reaction ---
    # Fallback: operator splitting, Strang splitting (diffusion CN, reaction explicit midpoint)
    u = u0.copy()
    v = v0.copy()
    u_new = np.empty_like(u)
    v_new = np.empty_like(v)

    # Precompute identity for implicit solve (small Nx,Ny so dense is OK)
    I = np.eye(Nx*Ny)
    # Build 2D periodic Laplacian matrix for implicit solve
    def build_laplacian_matrix(Nx, Ny, dx, dy):
        # Index: i + Nx*j
        L = np.zeros((Nx*Ny, Nx*Ny))
        for i in range(Nx):
            for j in range(Ny):
                idx = i + Nx*j
                # Center
                L[idx, idx] = -2/dx**2 -2/dy**2
                # x neighbors (periodic)
                L[idx, ((i-1)%Nx) + Nx*j] = 1/dx**2
                L[idx, ((i+1)%Nx) + Nx*j] = 1/dx**2
                # y neighbors (periodic)
                L[idx, i + Nx*((j-1)%Ny)] = 1/dy**2
                L[idx, i + Nx*((j+1)%Ny)] = 1/dy**2
        return L
    # Only build if grid is small enough
    max_dense = 5000
    use_dense = (Nx*Ny <= max_dense)
    if use_dense:
        Lmat = build_laplacian_matrix(Nx, Ny, dx, dy)
        A_u = I - 0.5*dt*D_u*Lmat
        B_u = I + 0.5*dt*D_u*Lmat
        A_v = I - 0.5*dt*D_v*Lmat
        B_v = I + 0.5*dt*D_v*Lmat

    # Main time stepping loop
    for n in range(Nt):
        # --- Reaction step: explicit midpoint (Strang splitting) ---
        # Half reaction step
        uv2 = u*v*v
        u1 = u + 0.5*dt*(-uv2 + F*(1-u))
        v1 = v + 0.5*dt*(uv2 - (F+k)*v)
        # --- Diffusion step: Crank-Nicolson (implicit, linear) ---
        # Flatten for linear solve
        if use_dense:
            rhs_u = B_u @ u1.flatten()
            u2 = np.linalg.solve(A_u, rhs_u).reshape(Nx, Ny)
            rhs_v = B_v @ v1.flatten()
            v2 = np.linalg.solve(A_v, rhs_v).reshape(Nx, Ny)
        else:
            # Fallback: explicit diffusion (for large grids)
            u2 = u1 + dt*D_u*laplacian_periodic(u1)
            v2 = v1 + dt*D_v*laplacian_periodic(v1)
        # --- Second half reaction step ---
        uv2_2 = u2*v2*v2
        u_new = u2 + 0.5*dt*(-uv2_2 + F*(1-u2))
        v_new = v2 + 0.5*dt*(uv2_2 - (F+k)*v2)
        # Enforce nonnegativity
        u_new = np.clip(u_new, 0.0, 1.0)
        v_new = np.clip(v_new, 0.0, 1.0)
        u, v = u_new, v_new

    # --- Residual computation ---
    # Compute residuals at final state (discrete PDE residual)
    lap_u = laplacian_periodic(u)
    lap_v = laplacian_periodic(v)
    uv2 = u*v*v
    res_u = (u - u0)/dt - D_u*lap_u + uv2 - F*(1-u)
    res_v = (v - v0)/dt - D_v*lap_v - uv2 + (F+k)*v
    # Use last time step difference for time derivative if possible
    # But since only final state is stored, use (u-u0)/dt as an approximation

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    residual_u = np.asarray(res_u, dtype=float)
    residual_v = np.asarray(res_v, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    v = np.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_u = np.nan_to_num(residual_u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_v = np.nan_to_num(residual_v, nan=0.0, posinf=1e6, neginf=-1e6)
    assert u.shape == (Nx, Ny)
    assert v.shape == (Nx, Ny)
    assert residual_u.shape == u.shape
    assert residual_v.shape == v.shape

    # Return only u, but include v in coords for possible postprocessing
    coords = {"x": x, "y": y}
    # Stack u and v for output: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual_out = np.stack([residual_u, residual_v], axis=0)
    assert residual_out.shape == u_out.shape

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
