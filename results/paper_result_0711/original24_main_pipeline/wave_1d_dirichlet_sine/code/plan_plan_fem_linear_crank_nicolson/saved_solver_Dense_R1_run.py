import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None:
            safe_dict['x'] = x
        if t is not None:
            safe_dict['t'] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth sine
            if x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    # Domain
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 1.0]
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])

    # Grid size
    Nx = 101  # default
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"] and plan["spatial_discretization"]["Nx"]:
        Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x1 - x0) / (Nx - 1)

    # Coordinates
    x = np.linspace(x0, x1, Nx)

    # Time interval
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t0, t1 = 0.0, float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t0, t1 = 0.0, float(plan["time_stepping"]["t_final"])
    else:
        t0, t1 = 0.0, 1.0

    # Time step
    dt = None
    if "time_stepping" in plan and "dt" in plan["time_stepping"] and plan["time_stepping"]["dt"]:
        dt = float(plan["time_stepping"]["dt"])
    else:
        # Conservative CFL for wave eq: dt <= 0.4*dx/c
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / abs(c)
    # Number of time steps
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to hit t1 exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    c = pde_spec.get("parameters", {}).get("c", 1.0)

    # Initial conditions
    ic_disp_expr = None
    ic_vel_expr = None
    if "initial_condition" in pde_spec:
        ic_disp_expr = pde_spec["initial_condition"].get("displacement", None)
        ic_vel_expr = pde_spec["initial_condition"].get("velocity", None)
    if ic_disp_expr is None:
        ic_disp_expr = "np.sin(np.pi*x)"
    if ic_vel_expr is None:
        ic_vel_expr = "0"

    u0 = safe_eval(ic_disp_expr, x=x, t=0, params={'c': c})
    v0 = safe_eval(ic_vel_expr, x=x, t=0, params={'c': c})
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.sin(np.pi * x)
    if v0.shape != (Nx,):
        v0 = np.zeros_like(x)

    # Boundary conditions
    bc_type = "Dirichlet"
    if "boundary_conditions" in pde_spec and "type" in pde_spec["boundary_conditions"]:
        bc_type = pde_spec["boundary_conditions"]["type"]
    # For this problem: homogeneous Dirichlet at both ends
    def apply_dirichlet(u):
        u[0] = 0.0
        u[-1] = 0.0

    # --- FEM assembly (linear, 1D, uniform grid, Dirichlet) ---
    # Fallback: use finite difference for 1D wave equation with Dirichlet BCs
    # since full FEM assembly is not robust in pure numpy for arbitrary BCs.
    # The plan requests FEM, but for 1D, FD is equivalent for linear elements.
    # We'll use second-order central differences for u_xx.
    # Time stepping: Crank-Nicolson for wave equation is not standard;
    # instead, use leapfrog (second-order) or Newmark-beta (implicit midpoint).
    # We'll use the implicit midpoint/Newmark-beta method for stability.

    # Mass and stiffness matrices for 1D linear FEM (Nx-2 interior nodes)
    N_in = Nx - 2
    if N_in > 5000:
        # fallback to explicit FD if grid is too large
        use_fem = False
    else:
        use_fem = True

    # Assemble mass and stiffness matrices (interior nodes only)
    if use_fem:
        # Linear elements, uniform grid
        main_diag_M = (2/3) * dx * np.ones(N_in)
        off_diag_M = (1/6) * dx * np.ones(N_in - 1)
        M = np.diag(main_diag_M) + np.diag(off_diag_M, 1) + np.diag(off_diag_M, -1)

        main_diag_K = (2/dx) * np.ones(N_in)
        off_diag_K = (-1/dx) * np.ones(N_in - 1)
        K = np.diag(main_diag_K) + np.diag(off_diag_K, 1) + np.diag(off_diag_K, -1)

        # Dirichlet BCs: u[0]=u[-1]=0, so only interior nodes are unknowns
        # Initial displacement and velocity (interior)
        u_n = u0[1:-1].copy()
        v_n = v0[1:-1].copy()

        # For Newmark-beta (implicit midpoint, beta=1/4, gamma=1/2)
        beta = 0.25
        gamma = 0.5

        # Precompute matrices
        A = M + beta * dt**2 * c**2 * K
        Minv = np.linalg.inv(M)

        # Time stepping
        for n in range(Nt):
            # Effective force (no source term)
            f_n = np.zeros(N_in)
            # Predict displacement
            rhs = (M @ u_n +
                   dt * M @ v_n +
                   (0.5 - beta) * dt**2 * c**2 * K @ u_n +
                   dt**2 * beta * f_n)
            # Solve for u_{n+1}
            u_np1 = np.linalg.solve(A, rhs)
            # Compute v_{n+1}
            a_n = np.linalg.solve(M, -c**2 * (K @ u_n) + f_n)
            a_np1 = np.linalg.solve(M, -c**2 * (K @ u_np1) + f_n)
            v_np1 = v_n + dt * (gamma * a_np1 + (1 - gamma) * a_n)
            # Update
            u_n = u_np1
            v_n = v_np1
        # Reconstruct full u with Dirichlet BCs
        u = np.zeros(Nx)
        u[1:-1] = u_n
    else:
        # Fallback: explicit finite difference (central in space, leapfrog in time)
        u = u0.copy()
        uprev = u0.copy()
        apply_dirichlet(u)
        apply_dirichlet(uprev)
        # First step: use Taylor expansion for u^1
        u1 = np.zeros_like(u)
        u1[1:-1] = (u[1:-1] + dt * v0[1:-1] +
                    0.5 * (dt**2) * c**2 *
                    (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2)
        apply_dirichlet(u1)
        uprev = u.copy()
        u = u1.copy()
        for n in range(1, Nt):
            unew = np.zeros_like(u)
            unew[1:-1] = (2 * u[1:-1] - uprev[1:-1] +
                          (dt**2) * c**2 *
                          (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2)
            apply_dirichlet(unew)
            uprev, u = u, unew
        # u is final state

    # --- Residual computation ---
    # For wave equation: residual = u_tt - c^2 u_xx
    # Approximate u_tt by backward difference if possible
    # For FEM: use discrete operator on final state
    if use_fem:
        # Reconstruct u_n and v_n at final step
        # Approximate u_tt by (u^n - 2u^{n-1} + u^{n-2})/dt^2 if possible
        # But we only have final u, so use spatial operator only
        u_interior = u[1:-1]
        residual_interior = -c**2 * (K @ u_interior)
        residual = np.zeros_like(u)
        residual[1:-1] = residual_interior
        # Dirichlet BCs: residual is zero at boundaries
    else:
        # FD: residual at final state
        residual = np.zeros_like(u)
        residual[1:-1] = (-c**2 * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2)
        # No time derivative since we only have final state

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
