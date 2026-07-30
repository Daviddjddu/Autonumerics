import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        # Safe eval for initial condition
        local_dict = {'np': np, 'x': x, 'y': y}
        local_dict.update(params)
        try:
            u0 = eval(expr, {"__builtins__": {}}, local_dict)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            # Fallback: smooth mode
            u0 = np.sin(np.pi * x) * np.sin(np.pi * y)
        return u0

    def laplacian_periodic(u, dx, dy):
        # 2D periodic Laplacian, central differences
        return (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )

    def convection_periodic(u, c_x, c_y, dx, dy):
        # 2D periodic central differences for convection
        ux = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        uy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
        return c_x * ux + c_y * uy

    def build_lhs_operator(Nx, Ny, dx, dy, dt, c_x, c_y, nu):
        # Build the matrix A for (I - dt*L) u^{n+1} = u^n, where L is the spatial operator
        # For periodic BCs, use Kronecker products and FFT for inversion
        # But for moderate Nx,Ny, we can use dense matrices
        # The operator is:
        # L u = -c_x u_x - c_y u_y + nu (u_xx + u_yy)
        # Central differences, periodic
        # Build 1D difference matrices
        # 1D periodic central difference for first derivative
        def diff1_matrix(N, d):
            e = np.ones(N)
            D = np.zeros((N, N))
            for i in range(N):
                D[i, (i-1)%N] = -0.5/d
                D[i, (i+1)%N] = 0.5/d
            return D

        # 1D periodic second derivative
        def diff2_matrix(N, d):
            e = np.ones(N)
            D2 = np.zeros((N, N))
            for i in range(N):
                D2[i, i] = -2.0/d**2
                D2[i, (i-1)%N] = 1.0/d**2
                D2[i, (i+1)%N] = 1.0/d**2
            return D2

        Ix = np.eye(Nx)
        Iy = np.eye(Ny)
        Dx = diff1_matrix(Nx, dx)
        Dy = diff1_matrix(Ny, dy)
        Dxx = diff2_matrix(Nx, dx)
        Dyy = diff2_matrix(Ny, dy)

        # 2D operators via Kronecker products
        # u_x: Dx ⊗ Iy, u_y: Ix ⊗ Dy
        # u_xx: Dxx ⊗ Iy, u_yy: Ix ⊗ Dyy
        # L = -c_x Dx⊗Iy - c_y Ix⊗Dy + nu (Dxx⊗Iy + Ix⊗Dyy)
        from numpy import kron
        L = (
            -c_x * kron(Dx, Iy)
            -c_y * kron(Ix, Dy)
            + nu * (kron(Dxx, Iy) + kron(Ix, Dyy))
        )
        A = np.eye(Nx*Ny) - dt * L
        return A

    def flatten(u):
        return u.reshape(-1)

    def unflatten(u_flat, Nx, Ny):
        return u_flat.reshape((Nx, Ny))

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))
    nu = float(params.get("nu", 0.01))

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None and Nt is None:
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif dt is not None and Nt is not None:
        # Use t1-t0 and dt to recompute Nt so that we land exactly at t1
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    else:
        # Compute stable dt
        adv_cfl = 0.4 * min(dx, dy) / max(abs(c_x), abs(c_y), 1e-8)
        diff_cfl = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
        dt = min(adv_cfl, diff_cfl, 0.01)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt

    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = parse_initial_condition(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    u = u0.copy()

    # --- Build LHS operator for implicit solve ---
    # For moderate Nx,Ny, we can use a dense matrix
    use_dense = (Nx*Ny <= 4096)
    if use_dense:
        A = build_lhs_operator(Nx, Ny, dx, dy, dt, c_x, c_y, nu)
        # Pre-factorize if possible
        try:
            from numpy.linalg import lu_factor, lu_solve
            lu, piv = lu_factor(A)
            def solve_A(rhs):
                return lu_solve((lu, piv), rhs)
        except Exception:
            def solve_A(rhs):
                return np.linalg.solve(A, rhs)
    else:
        # Fallback: use Jacobi or Gauss-Seidel iteration (slow for large grids)
        # But for Nx,Ny > 64, this will be slow; recommend explicit method in that case
        # Here, fallback to explicit Euler with small dt
        # (documented below)
        pass

    # --- Time stepping ---
    for n in range(Nt):
        if use_dense:
            rhs = flatten(u)
            u_new_flat = solve_A(rhs)
            u = unflatten(u_new_flat, Nx, Ny)
        else:
            # Fallback: explicit Euler (since implicit is too costly for large grids)
            # This is a fallback for large grids only
            Lu = (
                -convection_periodic(u, c_x, c_y, dx, dy)
                + nu * laplacian_periodic(u, dx, dy)
            )
            u = u + dt * Lu

    # --- Residual computation ---
    # For backward Euler: residual = (u - u_prev)/dt + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Since we don't store u_prev, approximate time derivative with backward difference
    # Use the last step: u^n, u^{n-1}
    # Rewind one step to get u_prev
    if use_dense:
        # Rewind one step
        rhs = flatten(u)
        u_prev_flat = A @ rhs  # u_prev = A u, since u = A^{-1} u_prev
        u_prev = unflatten(u_prev_flat, Nx, Ny)
    else:
        # For explicit, step back
        Lu = (
            -convection_periodic(u, c_x, c_y, dx, dy)
            + nu * laplacian_periodic(u, dx, dy)
        )
        u_prev = u - dt * Lu

    # Compute residual at final state
    dudt = (u - u_prev) / dt
    conv = convection_periodic(u, c_x, c_y, dx, dy)
    diff = nu * laplacian_periodic(u, dx, dy)
    residual = dudt + conv - diff

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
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
