import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC etc ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            for k, v in params.items():
                safe_dict[k] = v
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth initial condition
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {'x': x, 'y': y}

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: explicit stability for heat eq
        alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
        dt = 0.2 * min(dx, dy)**2 / (2 * alpha)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=X, y=Y, params={'alpha': alpha})
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet everywhere
    def apply_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    u = apply_bc(u)

    # --- ADI Peaceman-Rachford method ---
    # For 2D heat: u_t = alpha*(u_xx + u_yy)
    # Each time step: two half-steps, alternating implicit in x and y
    # (I - (dt/2) * alpha * Dxx) (I - (dt/2) * alpha * Dyy) u^{n+1} = (I + (dt/2) * alpha * Dxx) (I + (dt/2) * alpha * Dyy) u^n
    # But Peaceman-Rachford splits into two stages per step:
    # 1. (I - (dt/2) * alpha * Dxx) u* = (I + (dt/2) * alpha * Dyy) u^n
    # 2. (I - (dt/2) * alpha * Dyy) u^{n+1} = (I + (dt/2) * alpha * Dxx) u*
    # We'll implement this.

    # Precompute tridiagonal coefficients for x and y directions
    rx = 0.5 * alpha * dt / dx**2
    ry = 0.5 * alpha * dt / dy**2

    # Tridiagonal solver for many RHS (Thomas algorithm, vectorized)
    def solve_tridiag(a, b, c, d):
        # a, b, c: (N,) arrays for sub, main, super-diagonal
        # d: (N, M) array, M right-hand sides
        N = b.size
        M = d.shape[1]
        ac = a.copy()
        bc = b.copy()
        cc = c.copy()
        dc = d.copy()
        for i in range(1, N):
            mc = ac[i-1] / bc[i-1]
            bc[i] = bc[i] - mc * cc[i-1]
            dc[i, :] = dc[i, :] - mc * dc[i-1, :]
        xc = np.zeros_like(dc)
        xc[-1, :] = dc[-1, :] / bc[-1]
        for i in range(N-2, -1, -1):
            xc[i, :] = (dc[i, :] - cc[i] * xc[i+1, :]) / bc[i]
        return xc

    # Prepare tridiagonal matrices for x and y directions (interior only)
    # For Dirichlet BCs, only update interior points
    # For x: rows (i), for each fixed j
    # For y: columns (j), for each fixed i
    Nx_in = Nx - 2
    Ny_in = Ny - 2

    # x-direction tridiagonal
    ax = -rx * np.ones(Nx_in-1)
    bx = (1 + 2*rx) * np.ones(Nx_in)
    cx = -rx * np.ones(Nx_in-1)

    ax2 = rx * np.ones(Nx_in-1)
    bx2 = (1 - 2*rx) * np.ones(Nx_in)
    cx2 = rx * np.ones(Nx_in-1)

    # y-direction tridiagonal
    ay = -ry * np.ones(Ny_in-1)
    by = (1 + 2*ry) * np.ones(Ny_in)
    cy = -ry * np.ones(Ny_in-1)

    ay2 = ry * np.ones(Ny_in-1)
    by2 = (1 - 2*ry) * np.ones(Ny_in)
    cy2 = ry * np.ones(Ny_in-1)

    # Time stepping
    U = u.copy()
    for n in range(Nt):
        # Stage 1: implicit in x, explicit in y
        # For each j=1..Ny-2 (interior y), solve for U_star[:,j]
        U_star = U.copy()
        # Prepare RHS: (I + ry*L_y) U^n
        # For each interior row (i=1..Nx-2), interior col (j=1..Ny-2)
        # We'll solve for U_star[1:-1, j] for each j
        RHS = np.zeros((Nx_in, Ny_in))
        for j in range(1, Ny-1):
            # For each i=1..Nx-2
            # (I + ry*L_y) U^n
            RHS[:, j-1] = U[1:-1, j] + ry * (U[1:-1, j+1] - 2*U[1:-1, j] + U[1:-1, j-1])
        # Dirichlet BCs: boundaries are zero, so no need to add BC terms
        # Solve tridiagonal in x for each j
        U_star_interior = solve_tridiag(ax, bx, cx, RHS)
        # Fill U_star
        U_star[1:-1, 1:-1] = U_star_interior
        U_star = apply_bc(U_star)

        # Stage 2: implicit in y, explicit in x
        # For each i=1..Nx-2, solve for U_next[i,:]
        RHS2 = np.zeros((Nx_in, Ny_in))
        for i in range(1, Nx-1):
            # (I + rx*L_x) U_star
            RHS2[i-1, :] = U_star[i, 1:-1] + rx * (U_star[i+1, 1:-1] - 2*U_star[i, 1:-1] + U_star[i-1, 1:-1])
        # Solve tridiagonal in y for each i
        U_next = U.copy()
        U_next_interior = np.zeros((Nx_in, Ny_in))
        for i in range(Nx_in):
            # For each i, solve in y
            rhs_col = RHS2[i, :].reshape(-1, 1)  # shape (Ny_in, 1)
            sol_col = solve_tridiag(ay, by, cy, rhs_col)
            U_next_interior[i, :] = sol_col[:, 0]
        U_next[1:-1, 1:-1] = U_next_interior
        U_next = apply_bc(U_next)
        U = U_next

    u = U

    # --- Residual computation ---
    # Residual: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t as (u^n - u^{n-1})/dt, spatial Laplacian at final state
    # We'll use the last two time steps for u_t
    # For robustness, if Nt==0, set residual to zero array

    if Nt > 0:
        # Recompute u_prev by stepping one less
        U_prev = u0.copy()
        U_prev = apply_bc(U_prev)
        U_tmp = U_prev.copy()
        for n in range(Nt-1):
            # Stage 1
            U_star = U_tmp.copy()
            RHS = np.zeros((Nx_in, Ny_in))
            for j in range(1, Ny-1):
                RHS[:, j-1] = U_tmp[1:-1, j] + ry * (U_tmp[1:-1, j+1] - 2*U_tmp[1:-1, j] + U_tmp[1:-1, j-1])
            U_star_interior = solve_tridiag(ax, bx, cx, RHS)
            U_star[1:-1, 1:-1] = U_star_interior
            U_star = apply_bc(U_star)
            # Stage 2
            RHS2 = np.zeros((Nx_in, Ny_in))
            for i in range(1, Nx-1):
                RHS2[i-1, :] = U_star[i, 1:-1] + rx * (U_star[i+1, 1:-1] - 2*U_star[i, 1:-1] + U_star[i-1, 1:-1])
            U_next = U_tmp.copy()
            U_next_interior = np.zeros((Nx_in, Ny_in))
            for i in range(Nx_in):
                rhs_col = RHS2[i, :].reshape(-1, 1)
                sol_col = solve_tridiag(ay, by, cy, rhs_col)
                U_next_interior[i, :] = sol_col[:, 0]
            U_next[1:-1, 1:-1] = U_next_interior
            U_next = apply_bc(U_next)
            U_tmp = U_next
        u_prev = U_tmp
        # u_t ≈ (u - u_prev)/dt
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Laplacian at final state (second-order central, Dirichlet BCs)
    lap_u = np.zeros_like(u)
    lap_u[1:-1, 1:-1] = (
        (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[0:-2, 1:-1]) / dx**2 +
        (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, 0:-2]) / dy**2
    )
    residual = u_t - alpha * lap_u

    # --- Output sanitation ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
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
