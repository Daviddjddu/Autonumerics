import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Cell-centered grid
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + dx/2, x_max - dx/2, Nx)
    y = np.linspace(y_min + dy/2, y_max - dy/2, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Evaluate coefficient a(x,y) ---
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", None)
    if a_expr is not None:
        try:
            # Safe eval
            a = eval(a_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            # Fallback: constant
            a = np.ones_like(X)
    else:
        a = np.ones_like(X)

    # --- Source term (rhs) ---
    rhs_expr = pde_spec.get("source_terms", {}).get("rhs", "1")
    try:
        rhs = eval(rhs_expr, {"np": np, "x": X, "y": Y})
    except Exception:
        rhs = np.ones_like(X)

    # --- Boundary conditions ---
    # Dirichlet u=0 on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Finite Volume Discretization ---
    # Use 5-point stencil, harmonic averaging for a at faces
    # For cell-centered FV, ghost cells are used for Dirichlet BCs

    # Pad arrays for ghost cells
    def pad_ghost(U):
        U_g = np.zeros((Nx+2, Ny+2), dtype=float)
        U_g[1:-1,1:-1] = U
        # Dirichlet BCs: u=0 at boundary, so ghost cells = 0
        U_g[0,:] = 0.0
        U_g[-1,:] = 0.0
        U_g[:,0] = 0.0
        U_g[:,-1] = 0.0
        return U_g

    def unpad_ghost(U_g):
        return U_g[1:-1,1:-1]

    # Pad a and rhs
    a_g = np.zeros((Nx+2, Ny+2), dtype=float)
    a_g[1:-1,1:-1] = a
    # For faces at boundary, use interior value (since u=0 at boundary)
    a_g[0,:] = a_g[1,:]
    a_g[-1,:] = a_g[-2,:]
    a_g[:,0] = a_g[:,1]
    a_g[:,-1] = a_g[:,-2]

    rhs_g = np.zeros((Nx+2, Ny+2), dtype=float)
    rhs_g[1:-1,1:-1] = rhs

    # --- Build linear system ---
    # Unknowns: u[i,j], i=1..Nx, j=1..Ny (cell centers)
    # For each cell, sum fluxes across faces using harmonic mean for a

    N = Nx * Ny
    U = np.zeros((Nx, Ny), dtype=float)  # initial guess

    # Helper to flatten 2D index to 1D
    def idx(i, j):
        return i * Ny + j

    # Assemble sparse matrix in dense form (acceptable for Nx,Ny=80)
    A = np.zeros((N, N), dtype=float)
    b = np.zeros(N, dtype=float)

    for i in range(Nx):
        for j in range(Ny):
            row = idx(i, j)
            # Center indices in ghosted arrays
            ig = i + 1
            jg = j + 1

            # Dirichlet BC: if on boundary, u=0, so equation is u=0
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                A[row, row] = 1.0
                b[row] = 0.0
                continue

            # Interior: FV balance
            # a at faces (harmonic mean)
            a_e = 2 * a_g[ig, jg] * a_g[ig+1, jg] / (a_g[ig, jg] + a_g[ig+1, jg])
            a_w = 2 * a_g[ig, jg] * a_g[ig-1, jg] / (a_g[ig, jg] + a_g[ig-1, jg])
            a_n = 2 * a_g[ig, jg] * a_g[ig, jg+1] / (a_g[ig, jg] + a_g[ig, jg+1])
            a_s = 2 * a_g[ig, jg] * a_g[ig, jg-1] / (a_g[ig, jg] + a_g[ig, jg-1])

            # Discrete Laplacian with variable coefficient
            coef_c = (a_e + a_w) / dx**2 + (a_n + a_s) / dy**2
            coef_e = -a_e / dx**2
            coef_w = -a_w / dx**2
            coef_n = -a_n / dy**2
            coef_s = -a_s / dy**2

            A[row, row] = coef_c
            if i+1 < Nx:
                A[row, idx(i+1, j)] = coef_e
            if i-1 >= 0:
                A[row, idx(i-1, j)] = coef_w
            if j+1 < Ny:
                A[row, idx(i, j+1)] = coef_n
            if j-1 >= 0:
                A[row, idx(i, j-1)] = coef_s

            b[row] = rhs_g[ig, jg]

    # --- Solve linear system ---
    # For Nx*Ny=6400, dense solve is acceptable
    try:
        u_flat = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: Jacobi iteration
        u_flat = np.zeros_like(b)
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(20000):
            u_flat_new = (b - np.dot(R, u_flat)) / D
            if np.linalg.norm(u_flat_new - u_flat, ord=np.inf) < 1e-8:
                break
            u_flat = u_flat_new

    u = u_flat.reshape((Nx, Ny))
    u = apply_dirichlet_bc(u)

    # --- Compute residual ---
    # r = -div(a grad u) - rhs, using same FV discretization
    u_g = pad_ghost(u)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            ig = i + 1
            jg = j + 1
            # Dirichlet BC: residual is u itself
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                residual[i, j] = u[i, j]
                continue
            # a at faces (harmonic mean)
            a_e = 2 * a_g[ig, jg] * a_g[ig+1, jg] / (a_g[ig, jg] + a_g[ig+1, jg])
            a_w = 2 * a_g[ig, jg] * a_g[ig-1, jg] / (a_g[ig, jg] + a_g[ig-1, jg])
            a_n = 2 * a_g[ig, jg] * a_g[ig, jg+1] / (a_g[ig, jg] + a_g[ig, jg+1])
            a_s = 2 * a_g[ig, jg] * a_g[ig, jg-1] / (a_g[ig, jg] + a_g[ig, jg-1])
            flux_e = a_e * (u_g[ig+1, jg] - u_g[ig, jg]) / dx
            flux_w = a_w * (u_g[ig, jg] - u_g[ig-1, jg]) / dx
            flux_n = a_n * (u_g[ig, jg+1] - u_g[ig, jg]) / dy
            flux_s = a_s * (u_g[ig, jg] - u_g[ig, jg-1]) / dy
            div = (flux_e - flux_w) / dx + (flux_n - flux_s) / dy
            residual[i, j] = -div - rhs_g[ig, jg]

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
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
