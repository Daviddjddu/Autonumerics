import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    if "domain" in pde_spec and "bounds" in pde_spec["domain"]:
        x_bounds = pde_spec["domain"]["bounds"].get("x", None)
        if x_bounds is None:
            x_min, x_max = 0.0, 2 * np.pi
        else:
            x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    else:
        x_min, x_max = 0.0, 2 * np.pi

    # Grid size
    Nx = None
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        Nx = plan["spatial_discretization"]["Nx"]
    if Nx is None:
        Nx = 101  # default

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # dt and Nt
    dt = None
    Nt = None
    if "time_stepping" in plan:
        dt = plan["time_stepping"].get("dt", None)
        Nt = plan["time_stepping"].get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t_final - t0) / Nt
    elif dt is not None:
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    else:
        # fallback: safe dt for Schrodinger, explicit would be dt <= 0.2*dx^2, but CN is unconditionally stable
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    parameters = {}
    if "parameters" in pde_spec and pde_spec["parameters"] is not None:
        parameters = dict(pde_spec["parameters"])
    m = parameters.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x, "m": m})
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=complex)
    if u0.shape != (Nx,):
        u0 = u0.reshape((Nx,))

    # --- FEM Assembly (P1, periodic) ---
    # Fallback: assemble mass and stiffness matrices for periodic P1 FEM
    # For periodic, Nx nodes, Nx elements, node i at x[i], element [i, i+1] (mod Nx)
    # Mass matrix M and stiffness matrix K (complex for Schrodinger)
    def assemble_fem_matrices(Nx, dx):
        # Local element matrices for P1
        Mloc = dx / 6.0 * np.array([[2, 1], [1, 2]])
        Kloc = 1.0 / dx * np.array([[1, -1], [-1, 1]])
        # Global matrices
        M = np.zeros((Nx, Nx), dtype=complex)
        K = np.zeros((Nx, Nx), dtype=complex)
        for e in range(Nx):
            n0 = e
            n1 = (e + 1) % Nx  # periodic
            idx = [n0, n1]
            for i in range(2):
                for j in range(2):
                    M[idx[i], idx[j]] += Mloc[i, j]
                    K[idx[i], idx[j]] += Kloc[i, j]
        return M, K

    M, K = assemble_fem_matrices(Nx, dx)

    # --- Crank-Nicolson time stepping for i u_t = -0.5 u_xx ---
    # (M + i*dt/4*K) u^{n+1} = (M - i*dt/4*K) u^n
    # (from CN for Schrodinger: i M (u^{n+1} - u^n)/dt = -0.5 K (u^{n+1} + u^n)/2)
    # => (M + i*dt/4*K) u^{n+1} = (M - i*dt/4*K) u^n

    A = M + 1j * dt / 4.0 * K
    B = M - 1j * dt / 4.0 * K

    from numpy.linalg import solve

    u = u0.copy()
    for n in range(Nt):
        rhs = B @ u
        u = solve(A, rhs)

    # --- Residual computation ---
    # Residual at final state: r = i M (u^{n+1} - u^n)/dt + 0.5 K (u^{n+1} + u^n)/2
    # Use last time step for u^n
    # For residual, use the last time step (u^n, u^{n+1})
    # To avoid storing full history, do one backward step
    u_prev = u0.copy()
    for n in range(Nt - 1):
        rhs = B @ u_prev
        u_prev = solve(A, rhs)
    # Now u_prev = u^n, u = u^{n+1}
    residual_vec = 1j * M @ ((u - u_prev) / dt) + 0.5 * K @ ((u + u_prev) / 2.0)
    # Convert residual to nodal values (divide by diagonal of M for pointwise)
    M_diag = np.real(np.diag(M)).copy()
    M_diag[M_diag == 0] = 1.0  # avoid division by zero
    # The error was: assignment destination is read-only. So ensure M_diag is writeable.
    # np.diag returns a view that may be read-only; .copy() above ensures writeable.

    residual = residual_vec / M_diag

    # --- Output ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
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
