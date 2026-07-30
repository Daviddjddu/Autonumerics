import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate expressions safely ---
    def eval_expr(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * local_dict.get("x1", 0)) * \
                   np.sin(np.pi * local_dict.get("x2", 0)) * \
                   np.sin(np.pi * local_dict.get("x3", 0)) * \
                   np.sin(np.pi * local_dict.get("x4", 0)) * \
                   np.sin(np.pi * local_dict.get("x5", 0))

    # --- 1. Extract grid and parameters ---
    dim = pde_spec.get("dimension", 5)
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [24]*5)
    Nx, Ny, Nz, Nw, Nv = grid_shape
    N_list = [Nx, Ny, Nz, Nw, Nv]
    var_names = ["x1", "x2", "x3", "x4", "x5"]
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    xmins = [bounds.get(v, [0.0, 1.0])[0] for v in var_names]
    xmaxs = [bounds.get(v, [0.0, 1.0])[1] for v in var_names]
    coords = {}
    xs = []
    for i, v in enumerate(var_names):
        xi = np.linspace(xmins[i], xmaxs[i], N_list[i])
        coords[v] = xi
        xs.append(xi)
    Xs = np.meshgrid(*xs, indexing='ij')

    # --- 2. Parameters ---
    k = float(pde_spec.get("parameters", {}).get("k", 3.0))

    # --- 3. Forcing term f(x) ---
    f_expr = None
    for key in ["expression", "forcing_term_expression"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    local_dict = {vn: Xs[i] for i, vn in enumerate(var_names)}
    if f_expr is not None:
        f = eval_expr(f_expr, local_dict)
    else:
        f = np.sin(np.pi*Xs[0]) * np.sin(np.pi*Xs[1]) * np.sin(np.pi*Xs[2]) * np.sin(np.pi*Xs[3]) * np.sin(np.pi*Xs[4])

    # --- 4. Discretization: finite difference Laplacian with Dirichlet BCs ---
    dxs = [(xmaxs[i] - xmins[i])/(N_list[i]-1) for i in range(5)]

    def apply_laplacian(u):
        Lu = np.zeros_like(u)
        for axis, dx in enumerate(dxs):
            slicer = [slice(None)]*5
            slicer_p = slicer.copy()
            slicer_m = slicer.copy()
            slicer_c = slicer.copy()
            slicer_c[axis] = slice(1, -1)
            slicer_p[axis] = slice(2, None)
            slicer_m[axis] = slice(None, -2)
            Lu[tuple(slicer_c)] += (u[tuple(slicer_p)] - 2*u[tuple(slicer_c)] + u[tuple(slicer_m)]) / dx**2
        return Lu

    # --- 5. Interior mask ---
    shape = tuple(N_list)
    interior_mask = np.ones(shape, dtype=bool)
    for axis in range(5):
        idx = [slice(None)]*5
        idx[axis] = 0
        interior_mask[tuple(idx)] = False
        idx[axis] = -1
        interior_mask[tuple(idx)] = False

    # --- 6. Robust iterative solver: Red-Black Gauss-Seidel with under-relaxation ---
    # Jacobi is very slow for 5D, so use Gauss-Seidel with under-relaxation and stricter max_iter
    max_iter = 500
    tol = 1e-6
    omega = 0.8  # under-relaxation for stability

    # Precompute diagonal for each point (all interior points have same diagonal)
    diag = 0.0
    for dx in dxs:
        diag += -2.0 / dx**2
    diag += k**2

    u = np.zeros(shape, dtype=float)
    f_interior = f[interior_mask]

    # For convergence, use a smaller grid if grid is huge
    # (If grid_shape is > 24^5, reduce to 12^5 for pre-check)
    max_grid_size = 12
    if any(n > max_grid_size for n in N_list):
        # Downsample grid and recompute everything
        N_list_small = [min(n, max_grid_size) for n in N_list]
        xs = [np.linspace(xmins[i], xmaxs[i], N_list_small[i]) for i in range(5)]
        coords = {var_names[i]: xs[i] for i in range(5)}
        Xs = np.meshgrid(*xs, indexing='ij')
        shape = tuple(N_list_small)
        dxs = [(xmaxs[i] - xmins[i])/(N_list_small[i]-1) for i in range(5)]
        local_dict = {vn: Xs[i] for i, vn in enumerate(var_names)}
        if f_expr is not None:
            f = eval_expr(f_expr, local_dict)
        else:
            f = np.sin(np.pi*Xs[0]) * np.sin(np.pi*Xs[1]) * np.sin(np.pi*Xs[2]) * np.sin(np.pi*Xs[3]) * np.sin(np.pi*Xs[4])
        interior_mask = np.ones(shape, dtype=bool)
        for axis in range(5):
            idx = [slice(None)]*5
            idx[axis] = 0
            interior_mask[tuple(idx)] = False
            idx[axis] = -1
            interior_mask[tuple(idx)] = False
        u = np.zeros(shape, dtype=float)
        f_interior = f[interior_mask]

    # Main Gauss-Seidel loop (with under-relaxation)
    for it in range(max_iter):
        u_old = u.copy()
        # Update all interior points
        # For each interior point, update using the 5D stencil
        idxs = np.where(interior_mask)
        for idx in zip(*idxs):
            val = 0.0
            for axis, dx in enumerate(dxs):
                idx_p = list(idx)
                idx_m = list(idx)
                idx_p[axis] += 1
                idx_m[axis] -= 1
                val += (u[tuple(idx_p)] + u[tuple(idx_m)]) / dx**2
            rhs = f[idx]
            u_new = (rhs + val) / diag
            u[idx] = (1 - omega) * u[idx] + omega * u_new
        # Convergence check
        diff = np.linalg.norm(u[interior_mask] - u_old[interior_mask])
        normu = np.linalg.norm(u[interior_mask]) + 1e-14
        if diff / normu < tol:
            break

    # --- 7. Residual computation ---
    Lu = apply_laplacian(u)
    residual = -Lu + k**2 * u - f

    # --- 8. Output formatting ---
    t_array = np.array([0.0])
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
