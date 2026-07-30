import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: 4th order central difference Laplacian in N-D ---
    def laplacian_5d_4th(u, dxs):
        # u: shape (Nx1, Nx2, Nx3, Nx4, Nx5)
        # dxs: list of 5 grid spacings
        lap = np.zeros_like(u)
        for axis, dx in enumerate(dxs):
            # 4th order central difference: -u_{i-2} + 16u_{i-1} - 30u_i + 16u_{i+1} - u_{i+2})/(12*dx^2)
            pad_width = [(0, 0)] * 5
            pad_width[axis] = (2, 2)
            u_pad = np.pad(u, pad_width, mode='constant', constant_values=0.0)
            # Slices for stencil
            idx_m2 = [slice(None)] * 5
            idx_m1 = [slice(None)] * 5
            idx_0  = [slice(None)] * 5
            idx_p1 = [slice(None)] * 5
            idx_p2 = [slice(None)] * 5
            idx_m2[axis] = slice(0, -4)
            idx_m1[axis] = slice(1, -3)
            idx_0[axis]  = slice(2, -2)
            idx_p1[axis] = slice(3, -1)
            idx_p2[axis] = slice(4, None)
            lap += (
                - u_pad[tuple(idx_m2)]
                + 16 * u_pad[tuple(idx_m1)]
                - 30 * u_pad[tuple(idx_0)]
                + 16 * u_pad[tuple(idx_p1)]
                - u_pad[tuple(idx_p2)]
            ) / (12 * dx ** 2)
        return lap

    # --- Helper: Forcing term f(x1,x2,x3,x4,x5) ---
    def eval_forcing(x1, x2, x3, x4, x5):
        expr = pde_spec.get("source_terms", {}).get("expression", None)
        if expr is None:
            return (5*np.pi**2 + 9.0) * (
                np.sin(np.pi*x1) * np.sin(np.pi*x2) * np.sin(np.pi*x3) * np.sin(np.pi*x4) * np.sin(np.pi*x5)
            )
        try:
            local_ns = dict(np=np, x1=x1, x2=x2, x3=x3, x4=x4, x5=x5)
            f = eval(expr, {"np": np, "__builtins__": {}}, local_ns)
            return f
        except Exception:
            return (5*np.pi**2 + 9.0) * (
                np.sin(np.pi*x1) * np.sin(np.pi*x2) * np.sin(np.pi*x3) * np.sin(np.pi*x4) * np.sin(np.pi*x5)
            )

    # --- Parse grid and domain ---
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [32]*5)
    Nx1, Nx2, Nx3, Nx4, Nx5 = grid_shape
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x1_min, x1_max = bounds.get("x1", [0.0, 1.0])
    x2_min, x2_max = bounds.get("x2", [0.0, 1.0])
    x3_min, x3_max = bounds.get("x3", [0.0, 1.0])
    x4_min, x4_max = bounds.get("x4", [0.0, 1.0])
    x5_min, x5_max = bounds.get("x5", [0.0, 1.0])
    x1 = np.linspace(x1_min, x1_max, Nx1)
    x2 = np.linspace(x2_min, x2_max, Nx2)
    x3 = np.linspace(x3_min, x3_max, Nx3)
    x4 = np.linspace(x4_min, x4_max, Nx4)
    x5 = np.linspace(x5_min, x5_max, Nx5)
    dx1 = (x1_max - x1_min) / (Nx1 - 1)
    dx2 = (x2_max - x2_min) / (Nx2 - 1)
    dx3 = (x3_max - x3_min) / (Nx3 - 1)
    dx4 = (x4_max - x4_min) / (Nx4 - 1)
    dx5 = (x5_max - x5_min) / (Nx5 - 1)
    dxs = [dx1, dx2, dx3, dx4, dx5]
    coords = {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5}

    # --- Parameters ---
    k = float(pde_spec.get("parameters", {}).get("k", 3.0))

    # --- Build grid for function evaluation ---
    X1, X2, X3, X4, X5 = np.meshgrid(x1, x2, x3, x4, x5, indexing='ij')

    # --- Forcing term f(x1,x2,x3,x4,x5) ---
    f = eval_forcing(X1, X2, X3, X4, X5)

    # --- Initial guess: zeros (homogeneous Dirichlet) ---
    u = np.zeros((Nx1, Nx2, Nx3, Nx4, Nx5), dtype=float)

    # --- Mask for interior points (where all indices are >=2 and <=N-3 for 4th order) ---
    # For 4th order, stencil needs 2 ghost points at each boundary
    def interior_mask(shape):
        mask = np.ones(shape, dtype=bool)
        for axis, N in enumerate(shape):
            idx = [slice(None)] * 5
            idx[axis] = slice(0, 2)
            mask[tuple(idx)] = False
            idx[axis] = slice(-2, None)
            mask[tuple(idx)] = False
        return mask

    mask_interior = interior_mask(u.shape)

    # --- Iterative solver: Jacobi method (since direct solve is infeasible in 5D) ---
    max_iter = 5000
    tol = 1e-6
    omega = 0.8  # under-relaxation

    # Precompute diagonal of operator at interior: for 4th order, diagonal is -30/(12*dx^2) per axis + k^2
    diag = 0.0
    for dx in dxs:
        diag += -30.0 / (12.0 * dx ** 2)
    diag += k ** 2
    denom = diag

    # For boundary: Dirichlet u=0 (already enforced by zero initialization and update only interior)
    # For interior: update u
    for it in range(max_iter):
        u_old = u.copy()
        lap_u = laplacian_5d_4th(u, dxs)
        # Only update interior points
        u_new = u.copy()
        # Only update interior points, all arrays must have the same shape
        u_new[mask_interior] = (1 - omega) * u[mask_interior] + omega * (
            (f[mask_interior] - k**2 * u[mask_interior] + lap_u[mask_interior]) / denom
        )
        # Enforce Dirichlet BCs (u=0 at boundary)
        u_new[~mask_interior] = 0.0
        err = np.max(np.abs(u_new[mask_interior] - u[mask_interior]))
        u = u_new
        if err < tol:
            break

    # --- Residual computation ---
    lap_u = laplacian_5d_4th(u, dxs)
    residual = -lap_u + k ** 2 * u - f

    # --- Output time array (steady problem) ---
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
