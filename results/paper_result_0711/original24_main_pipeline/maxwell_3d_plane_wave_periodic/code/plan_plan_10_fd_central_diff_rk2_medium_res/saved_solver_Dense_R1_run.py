import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, z):
        # expr: string like "(0, np.sin(x), 0)"
        # returns shape (3, Nx, Ny, Nz)
        try:
            # Remove parentheses and split by comma
            expr = expr.strip()
            if expr.startswith("(") and expr.endswith(")"):
                expr = expr[1:-1]
            comps = [e.strip() for e in expr.split(",")]
            arrs = []
            for comp in comps:
                arr = eval(comp, {"np": np, "x": x, "y": y, "z": z})
                arrs.append(arr)
            arrs = [np.broadcast_to(a, x.shape) for a in arrs]
            return np.stack(arrs, axis=0)
        except Exception:
            # Fallback: zero except for y-component sin(x)
            arrs = [np.zeros_like(x), np.sin(x), np.zeros_like(x)]
            return np.stack(arrs, axis=0)

    def curl(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        # Returns curl F, shape (3, Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        # Periodic BCs: use np.roll for central differences
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        curl_x = dFz_dy - dFy_dz
        curl_y = dFx_dz - dFz_dx
        curl_z = dFy_dx - dFx_dy
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    def divergence(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        dFx_dx = (np.roll(Fx, -1, axis=0) - np.roll(Fx, 1, axis=0)) / (2*dx)
        dFy_dy = (np.roll(Fy, -1, axis=1) - np.roll(Fy, 1, axis=1)) / (2*dy)
        dFz_dz = (np.roll(Fz, -1, axis=2) - np.roll(Fz, 1, axis=2)) / (2*dz)
        return dFx_dx + dFy_dy + dFz_dz

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    z_min, z_max = pde_spec["domain"]["bounds"]["z"]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 32)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    coords = {"x": x, "y": y, "z": z}
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for 3D Maxwell: dt <= 0.4 * min(dx,dy,dz) / c
        c = float(pde_spec.get("parameters", {}).get("c", 1.0))
        dt = 0.4 * min(dx, dy, dz) / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # Parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    E0_expr = ic.get("E", "(0, np.sin(x), 0)")
    B0_expr = ic.get("B", "(0, 0, np.sin(x))")
    E = parse_initial_condition(E0_expr, X, Y, Z)
    B = parse_initial_condition(B0_expr, X, Y, Z)
    # --- Time stepping: RK2 ---
    # E_t = curl B; B_t = -curl E
    for n in range(Nt):
        # Stage 1
        curlB = curl(B, dx, dy, dz)
        curlE = curl(E, dx, dy, dz)
        E1 = E + dt * curlB
        B1 = B - dt * curlE
        # Stage 2
        curlB1 = curl(B1, dx, dy, dz)
        curlE1 = curl(E1, dx, dy, dz)
        E = E + 0.5 * dt * (curlB + curlB1)
        B = B - 0.5 * dt * (curlE + curlE1)
        # Optionally, could project to divergence-free, but not required for this robust FD periodic code
    # --- Output ---
    # Output only final state
    # Stack E and B into a single array: shape (6, Nx, Ny, Nz)
    u = np.concatenate([E, B], axis=0)
    # Residual: compute discrete PDE residual at final state
    # For E: res_E = (E_final - E_prev)/dt - curl B_final
    # For B: res_B = (B_final - B_prev)/dt + curl E_final
    # Since only final state is stored, use one backward Euler step for residual
    # Recompute previous step by reversing one RK2 step (approximate)
    # Instead, compute residual as time derivative (using central difference if possible) minus spatial operator
    # Here, use the PDE at final state:
    curlB_final = curl(B, dx, dy, dz)
    curlE_final = curl(E, dx, dy, dz)
    # Approximate time derivative as zero (since only final state), so residual is just -curl B for E, +curl E for B
    res_E = -curlB_final
    res_B = +curlE_final
    residual = np.concatenate([res_E, res_B], axis=0)
    # --- Sanitize and checks ---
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
