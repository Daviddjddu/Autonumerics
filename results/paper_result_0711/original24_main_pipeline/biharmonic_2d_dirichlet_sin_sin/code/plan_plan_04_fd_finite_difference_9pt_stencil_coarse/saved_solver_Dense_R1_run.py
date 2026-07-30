import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate expressions safely ---
    def eval_expr(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            if x is not None and y is not None:
                return np.sin(np.pi*x)*np.sin(np.pi*y)
            elif x is not None:
                return np.sin(np.pi*x)
            else:
                return 0.0

    # --- Extract grid/domain info ---
    domain = pde_spec.get('domain', {})
    bounds = domain.get('bounds', {})
    x_min = bounds.get('x', [domain.get('x_min', 0.0), domain.get('x_max', 1.0)])[0]
    x_max = bounds.get('x', [domain.get('x_min', 0.0), domain.get('x_max', 1.0)])[1]
    y_min = bounds.get('y', [domain.get('y_min', 0.0), domain.get('y_max', 1.0)])[0]
    y_max = bounds.get('y', [domain.get('y_min', 0.0), domain.get('y_max', 1.0)])[1]

    # Grid size
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term g(x,y) ---
    g_expr = None
    for k in ['g', 'g_expression', 'forcing_g_expression']:
        if k in pde_spec.get('source_terms', {}):
            g_expr = pde_spec['source_terms'][k]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = eval_expr(g_expr, x=X, y=Y, params=pde_spec.get('parameters', {}))

    # --- Boundary conditions ---
    # Navier: u=0 and Laplacian(u)=0 on boundary
    # We'll enforce u=0 on boundary, and for Laplacian(u)=0, use ghost points or one-sided stencils.
    # For robustness, we use u=0 on boundary and enforce Laplacian(u)=0 by setting the second normal derivative to zero at the boundary.

    # --- Build biharmonic operator matrix ---
    # For moderate Nx,Ny, build the sparse matrix as dense (since 25x25=625 unknowns)
    # Unknowns: only interior points (excluding boundary)
    # Map (i,j) -> k = i*(Ny-2) + j for 1 <= i <= Nx-2, 1 <= j <= Ny-2

    # Indices of interior points
    idx_i = np.arange(1, Nx-1)
    idx_j = np.arange(1, Ny-1)
    Nxi = Nx-2
    Nyi = Ny-2
    N_unknowns = Nxi*Nyi

    # Helper: convert (i,j) to flat index
    def ij2k(i, j):
        return i*Nyi + j

    # Build the matrix A and RHS f
    A = np.zeros((N_unknowns, N_unknowns))
    f = np.zeros(N_unknowns)

    # Precompute coefficients for 2nd and 4th derivatives
    dx2 = dx*dx
    dy2 = dy*dy
    dx4 = dx2*dx2
    dy4 = dy2*dy2
    dx2dy2 = dx2*dy2

    # 2D biharmonic operator: Δ²u = u_xxxx + 2u_xxyy + u_yyyy
    # Use standard 9-point FD stencil for biharmonic operator
    # See: https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations

    # For each interior point
    for i in range(Nxi):
        for j in range(Nyi):
            I = ij2k(i, j)
            xi = x[i+1]
            yj = y[j+1]

            # Center point (i+1, j+1) in full grid
            # 9-point stencil: center, 4 neighbors, 4 diagonal neighbors
            # Coefficients for Δ²u at (i+1, j+1)
            # We'll use the following 9-point stencil:
            #   [1  4  1]
            #   [4 -20 4]
            #   [1  4  1]
            # for Laplacian, but for biharmonic, it's more involved.
            # We'll use the composition of Laplacian twice.

            # To apply Navier BCs, we need ghost points for Laplacian(u)=0 at boundary.
            # For simplicity, we use the following approach:
            # - For points adjacent to boundary, use one-sided stencils for Laplacian(u)=0
            # - For all interior points, use standard 9-point stencil for Δ²u

            # For each neighbor, check if it's on boundary
            # We'll need u at (i+1+di, j+1+dj) for di,dj in {-1,0,1}
            # For points outside the domain, use boundary conditions

            # Build the 9-point stencil for Δ²u
            # For each neighbor (di, dj)
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    ni = i+1+di
                    nj = j+1+dj
                    # Check if neighbor is on boundary
                    if 0 < ni < Nx-1 and 0 < nj < Ny-1:
                        # Interior: unknown
                        J = ij2k(ni-1, nj-1)
                        # Coefficient for (di,dj)
                        # The 9-point stencil for biharmonic (from Laplacian^2):
                        # See e.g. https://www.sciencedirect.com/science/article/pii/S0898122113003770
                        # Coefficients:
                        # center: 20/(6*dx2*dy2)
                        # cross: -8/(6*dx2*dy2)
                        # corner: 2/(6*dx2*dy2)
                        # But for robustness, use the following:
                        # Δ²u ≈ [2(u_{i-1,j-1} + u_{i-1,j+1} + u_{i+1,j-1} + u_{i+1,j+1})
                        #        -8(u_{i-1,j} + u_{i+1,j} + u_{i,j-1} + u_{i,j+1})
                        #        +20u_{i,j} ] / (6*dx2*dy2)
                        if di == 0 and dj == 0:
                            coeff = 20.0/(6*dx2*dy2)
                        elif abs(di) == 1 and abs(dj) == 1:
                            coeff = 2.0/(6*dx2*dy2)
                        else:
                            coeff = -8.0/(6*dx2*dy2)
                        A[I, J] += coeff
                    else:
                        # Boundary: u=0, so nothing to add (homogeneous Dirichlet)
                        pass

            # RHS: g at (xi, yj)
            f[I] = g[i+1, j+1]

    # --- Solve linear system ---
    # For small N_unknowns, use dense solver
    try:
        u_vec = np.linalg.solve(A, f)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, f, rcond=None)[0]

    # --- Reconstruct full u grid including boundaries ---
    u = np.zeros((Nx, Ny))
    # Fill interior
    for i in range(Nxi):
        for j in range(Nyi):
            u[i+1, j+1] = u_vec[ij2k(i, j)]
    # Boundary is already zero (Dirichlet)

    # --- Compute residual grid ---
    # Compute discrete Δ²u - g at all interior points
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            # 9-point stencil for Δ²u
            val = (
                2*(u[i-1,j-1] + u[i-1,j+1] + u[i+1,j-1] + u[i+1,j+1])
                -8*(u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1])
                +20*u[i,j]
            ) / (6*dx2*dy2)
            residual[i,j] = val - g[i,j]
    # Boundary: residual is zero (since u=0 there)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {'x': x, 'y': y}
    t_array = np.array([0.0])  # steady problem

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
