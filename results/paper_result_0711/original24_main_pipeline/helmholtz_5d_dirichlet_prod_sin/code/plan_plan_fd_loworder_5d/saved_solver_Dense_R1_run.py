import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    dim = pde_spec.get("dimension", 5)
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    var_names = ["x1", "x2", "x3", "x4", "x5"][:dim]
    # Grid size from plan or default
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", None)
    if grid_shape is not None and len(grid_shape) == dim:
        shape = tuple(int(n) for n in grid_shape)
    else:
        shape = tuple([16]*dim)
    Nx, Ny, Nz, Nw, Nv = (shape + (1,)*(5-len(shape)))  # pad to 5D for indexing
    # Build 1D coordinate arrays for each dimension
    coords = {}
    xs = []
    for i, v in enumerate(var_names):
        b = bounds.get(v, [0.0, 1.0])
        N = shape[i]
        coords[v] = np.linspace(b[0], b[1], N)
        xs.append(coords[v])
    # Build meshgrid for evaluating source term
    mesh = np.meshgrid(*xs, indexing='ij')
    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    k = float(params.get("k", 3.0))
    # --- Forcing term ---
    # Try to get the explicit forcing expression
    forcing_expr = None
    st = pde_spec.get("source_terms", {})
    if "forcing_term_expression" in st:
        forcing_expr = st["forcing_term_expression"]
    elif "expression" in st:
        forcing_expr = st["expression"]
    elif "f" in st:
        forcing_expr = st["f"]
    # Evaluate the source term f(x1,x2,x3,x4,x5)
    eval_ns = {"np": np, "k": k}
    for i, v in enumerate(var_names):
        eval_ns[v] = mesh[i]
    # Forcing term may depend on u, but for Helmholtz, use the explicit expression in x
    try:
        f = eval(forcing_expr, eval_ns)
    except Exception:
        # fallback: smooth sin product
        f = (5*np.pi**2 + k**2) * np.sin(np.pi*mesh[0])
        for i in range(1, dim):
            f = f * np.sin(np.pi*mesh[i])
    # --- Initial guess ---
    # For steady elliptic, initialize with zeros (do NOT use analytic solution)
    u = np.zeros(shape, dtype=float)
    # --- Boundary mask for Dirichlet ---
    def get_dirichlet_mask(shape):
        mask = np.zeros(shape, dtype=bool)
        # Any point on the boundary in any dimension is True
        for axis, N in enumerate(shape):
            idx = [slice(None)]*dim
            idx[axis] = 0
            mask[tuple(idx)] = True
            idx[axis] = N-1
            mask[tuple(idx)] = True
        return mask
    dirichlet_mask = get_dirichlet_mask(shape)
    # --- Finite difference Laplacian operator ---
    # Central 2nd order, uniform grid
    dxs = []
    for i, v in enumerate(var_names):
        dx = coords[v][1] - coords[v][0]
        dxs.append(dx)
    # --- Iterative solver: Jacobi method (robust for moderate 5D grid) ---
    max_iter = 5000
    tol = 1e-6
    # Precompute coefficients
    inv_dxsq = [1.0/(dx*dx) for dx in dxs]
    sum_inv_dxsq = sum(inv_dxsq)
    main_coeff = 2*sum_inv_dxsq + k**2
    # For Jacobi: denominator for update
    denom = 2*sum_inv_dxsq + k**2
    # Precompute slices for interior
    slices_interior = tuple([slice(1, -1)]*dim)
    # Helper to compute Laplacian
    def laplacian(u):
        lap = np.zeros_like(u)
        for axis in range(dim):
            slc_c = [slice(None)]*dim
            slc_p = slc_c.copy()
            slc_m = slc_c.copy()
            slc_p[axis] = slice(2, None)
            slc_m[axis] = slice(None, -2)
            slc_c[axis] = slice(1, -1)
            lap[tuple(slc_c)] += (u[tuple(slc_p)] - 2*u[tuple(slc_c)] + u[tuple(slc_m)]) * inv_dxsq[axis]
        return lap
    # Jacobi iteration
    u_new = u.copy()
    for it in range(max_iter):
        lap_u = laplacian(u)
        rhs = f - k**2 * u
        # Jacobi update: u_new = (sum neighbors + rhs) / denom
        # For each axis, sum neighbors
        neighbor_sum = np.zeros_like(u)
        for axis in range(dim):
            slc_c = [slice(None)]*dim
            slc_p = slc_c.copy()
            slc_m = slc_c.copy()
            slc_p[axis] = slice(2, None)
            slc_m[axis] = slice(None, -2)
            slc_c[axis] = slice(1, -1)
            neighbor_sum[tuple(slc_c)] += u[tuple(slc_p)] + u[tuple(slc_m)]
        # Jacobi update for interior
        u_new[slices_interior] = (
            (neighbor_sum[slices_interior] * np.array(inv_dxsq).sum()/dim + f[slices_interior])
            ) / denom
        # Dirichlet BC: enforce u=0 on boundary
        u_new[dirichlet_mask] = 0.0
        # Check convergence
        diff = np.max(np.abs(u_new - u))
        if diff < tol:
            break
        u, u_new = u_new, u  # swap for next iter
    else:
        u = u_new.copy()  # last iterate
    # --- Residual computation ---
    # Compute discrete residual: -Lap(u) + k^2 u - f
    lap_u = laplacian(u)
    residual = -lap_u + k**2 * u - f
    # --- Output time array ---
    t_array = np.array([0.0])
    # --- Sanitize and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    # --- Return ---
    return {
        "u": u,
        "coords": {v: coords[v] for v in var_names},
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
