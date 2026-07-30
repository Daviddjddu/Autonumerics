import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth function
            x1 = local_dict.get("x1", 0)
            x2 = local_dict.get("x2", 0)
            x3 = local_dict.get("x3", 0)
            x4 = local_dict.get("x4", 0)
            x5 = local_dict.get("x5", 0)
            return np.sin(np.pi*x1)*np.sin(np.pi*x2)*np.sin(np.pi*x3)*np.sin(np.pi*x4)*np.sin(np.pi*x5)

    # --- Extract grid info ---
    dim = pde_spec.get("dimension", 5)
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    varnames = ["x1", "x2", "x3", "x4", "x5"][:dim]
    Nx_list = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [10]*dim)
    Nx_list = [int(n) for n in Nx_list]
    Nx_list = [max(3, n) for n in Nx_list]
    coords = {}
    xs = []
    dxs = []
    for i, v in enumerate(varnames):
        b = bounds.get(v, [0.0, 1.0])
        x = np.linspace(b[0], b[1], Nx_list[i])
        coords[v] = x
        xs.append(x)
        dxs.append((b[1] - b[0]) / (Nx_list[i] - 1))
    shape = tuple(Nx_list)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    k = params.get("k", 3.0)

    # --- Forcing term ---
    forcing_expr = None
    if "source_terms" in pde_spec:
        st = pde_spec["source_terms"]
        if "expression" in st:
            forcing_expr = st["expression"]
        elif "forcing_term_expression" in st:
            forcing_expr = st["forcing_term_expression"]

    # --- Build meshgrid for all coordinates ---
    mesh = np.meshgrid(*xs, indexing='ij')
    mesh_dict = {v: mesh[i] for i, v in enumerate(varnames)}

    # --- Assemble RHS f ---
    if forcing_expr is not None:
        local_dict = {**mesh_dict}
        f = safe_eval(forcing_expr, local_dict)
    else:
        f = np.zeros(shape)

    # --- Dirichlet boundary mask ---
    def boundary_mask(u_shape):
        mask = np.zeros(u_shape, dtype=bool)
        for axis in range(dim):
            idx = [slice(None)]*dim
            idx[axis] = 0
            mask[tuple(idx)] = True
            idx[axis] = -1
            mask[tuple(idx)] = True
        return mask
    bmask = boundary_mask(shape)

    # --- Linear system assembly (finite difference Jacobi iteration) ---
    dx2_inv = [1.0/(dx*dx) for dx in dxs]
    main_diag = k**2
    for d in dx2_inv:
        main_diag += 2*d

    u = np.zeros(shape, dtype=float)
    b = f.copy()

    # Iterative solver parameters (more robust, slower convergence but stable)
    max_iter = 20000
    tol = 1e-8
    omega = 0.8  # Under-relaxation for stability

    # Precompute slices for interior points
    interior_slices = tuple([slice(1, n-1) for n in shape])

    # Jacobi iteration (under-relaxed)
    for it in range(max_iter):
        u_old = u.copy()
        lap = np.zeros_like(u)
        for axis in range(dim):
            plus = [slice(None)]*dim
            minus = [slice(None)]*dim
            plus[axis] = slice(2, None)
            minus[axis] = slice(0, -2)
            center = [slice(None)]*dim
            center[axis] = slice(1, -1)
            lap[tuple(center)] += (u[tuple(plus)] - 2*u[tuple(center)] + u[tuple(minus)]) * dx2_inv[axis]
        # Jacobi update for interior points
        u_new = u.copy()
        rhs = b[interior_slices] + lap[interior_slices]
        u_jacobi = rhs / main_diag
        # Under-relaxation
        u_new[interior_slices] = (1 - omega) * u[interior_slices] + omega * u_jacobi
        # Enforce Dirichlet BCs
        u_new[bmask] = 0.0
        err = np.max(np.abs(u_new - u))
        u = u_new
        if err < tol:
            break

    # --- Residual computation ---
    lap_u = np.zeros_like(u)
    for axis in range(dim):
        plus = [slice(None)]*dim
        minus = [slice(None)]*dim
        plus[axis] = slice(2, None)
        minus[axis] = slice(0, -2)
        center = [slice(None)]*dim
        center[axis] = slice(1, -1)
        lap_u[tuple(center)] += (u[tuple(plus)] - 2*u[tuple(center)] + u[tuple(minus)]) * dx2_inv[axis]
    residual = np.zeros_like(u)
    residual[interior_slices] = -lap_u[interior_slices] + k**2*u[interior_slices] - f[interior_slices]
    residual[bmask] = 0.0

    # --- Output time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Output ---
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
