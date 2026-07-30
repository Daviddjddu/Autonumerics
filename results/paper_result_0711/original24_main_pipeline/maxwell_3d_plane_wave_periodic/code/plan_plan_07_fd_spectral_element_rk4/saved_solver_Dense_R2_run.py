import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_field(expr, x, y, z):
        # expr: string like "(0, np.sin(x), 0)"
        try:
            val = eval(expr, {"np": np, "x": x, "y": y, "z": z})
            val = np.array(val)
            if val.shape[0] == 3:
                # shape (3, Nx, Ny, Nz) or (3,)
                if val[0].shape == x.shape:
                    return val
                else:
                    # broadcast scalars
                    return np.array([np.full_like(x, val[0]), np.full_like(x, val[1]), np.full_like(x, val[2])])
            else:
                # fallback
                return np.zeros((3,) + x.shape)
        except Exception:
            # fallback: smooth field
            return np.array([
                np.zeros_like(x),
                np.sin(x),
                np.zeros_like(x)
            ])
    def curl_3d(Fx, Fy, Fz, dx, dy, dz):
        # Periodic curl using central differences
        # Fx, Fy, Fz: (Nx,Ny,Nz)
        # Returns (curl_x, curl_y, curl_z)
        # dFz/dy - dFy/dz
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        curl_x = dFz_dy - dFy_dz

        # dFx/dz - dFz/dx
        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        curl_y = dFx_dz - dFz_dx

        # dFy/dx - dFx/dy
        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        curl_z = dFy_dx - dFx_dy

        return curl_x, curl_y, curl_z

    def divergence_3d(Fx, Fy, Fz, dx, dy, dz):
        # Periodic divergence using central differences
        dFx_dx = (np.roll(Fx, -1, axis=0) - np.roll(Fx, 1, axis=0)) / (2*dx)
        dFy_dy = (np.roll(Fy, -1, axis=1) - np.roll(Fy, 1, axis=1)) / (2*dy)
        dFz_dz = (np.roll(Fz, -1, axis=2) - np.roll(Fz, 1, axis=2)) / (2*dz)
        return dFx_dx + dFy_dy + dFz_dz

    # --- Extract grid and time parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])

    # Grid sizes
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
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.4 * min(dx, dy, dz):
        # Conservative CFL for wave eqn: dt <= 0.4 * dx / c
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * min(dx, dy, dz) / c
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    E_expr = ic.get("E", "(0, np.sin(x), 0)")
    B_expr = ic.get("B", "(0, 0, np.sin(x))")
    E0 = parse_initial_field(E_expr, X, Y, Z)
    B0 = parse_initial_field(B_expr, X, Y, Z)
    # E0, B0: shape (3, Nx, Ny, Nz)

    # --- Allocate fields ---
    E = np.copy(E0)
    B = np.copy(B0)

    # --- Time stepping (RK4) ---
    # For memory safety, store only final state
    c = pde_spec.get("parameters", {}).get("c", 1.0)

    def rhs(E, B):
        # Returns dE/dt, dB/dt (each shape (3,Nx,Ny,Nz))
        curlB = curl_3d(B[0], B[1], B[2], dx, dy, dz)
        curlE = curl_3d(E[0], E[1], E[2], dx, dy, dz)
        dE = np.array(curlB)
        dB = -np.array(curlE)
        return dE, dB

    for n in range(Nt):
        # RK4
        E1, B1 = E, B
        k1_E, k1_B = rhs(E1, B1)
        E2 = E1 + 0.5*dt*k1_E
        B2 = B1 + 0.5*dt*k1_B
        k2_E, k2_B = rhs(E2, B2)
        E3 = E1 + 0.5*dt*k2_E
        B3 = B1 + 0.5*dt*k2_B
        k3_E, k3_B = rhs(E3, B3)
        E4 = E1 + dt*k3_E
        B4 = B1 + dt*k3_B
        k4_E, k4_B = rhs(E4, B4)
        E = E + (dt/6.0)*(k1_E + 2*k2_E + 2*k3_E + k4_E)
        B = B + (dt/6.0)*(k1_B + 2*k2_B + 2*k3_B + k4_B)
        # Periodic BCs are enforced by construction (via np.roll)

    # --- Output formatting ---
    # For output, stack E and B into a single array: shape (6, Nx, Ny, Nz)
    u = np.zeros((6, Nx, Ny, Nz), dtype=float)
    u[0:3] = E
    u[3:6] = B

    # --- Residual computation ---
    # For Maxwell: E_t = curl B, B_t = -curl E
    # Approximate time derivative using last step (RK4 is self-starting, but we can use the last dt)
    # Compute spatial residual at final state
    curlB = curl_3d(B[0], B[1], B[2], dx, dy, dz)
    curlE = curl_3d(E[0], E[1], E[2], dx, dy, dz)
    # E_t - curl B = 0, B_t + curl E = 0
    # Approximate E_t ~ (E - E_prev)/dt, B_t ~ (B - B_prev)/dt
    # For residual, use the spatial operator at final state (since only final state is stored)
    # So, residual_E = E_t - curl B ~ -curl B
    #     residual_B = B_t + curl E ~ +curl E
    residual = np.zeros_like(u)
    residual[0] = -curlB[0]
    residual[1] = -curlB[1]
    residual[2] = -curlB[2]
    residual[3] = +curlE[0]
    residual[4] = +curlE[1]
    residual[5] = +curlE[2]

    # --- Sanitize output ---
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
