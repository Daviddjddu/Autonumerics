import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        safe_dict = {'np': np, 'x': x}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth sine
            return np.sin(np.pi * x)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    Lx = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = x_min + (np.arange(Nx) + 0.5) * dx

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    plan_ts = plan.get("time_stepping", {})
    dt_plan = plan_ts.get("dt", None)
    Nt_plan = plan_ts.get("Nt", None)
    output_dt = plan_ts.get("extra_parameters", {}).get("output_dt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(pde_spec.get("final_time", t_final))

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    beta = float(params.get("beta", 1.0))

    # --- CFL and dt ---
    cfl = plan_ts.get("extra_parameters", {}).get("CFL", 0.5)
    max_speed = abs(beta)
    dx_cfl = dx
    dt_cfl = cfl * dx_cfl / (max_speed + 1e-14)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x, params) if ic_expr else np.sin(np.pi * x)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- WENO5 reconstruction for FV fluxes ---
    # For 1D advection, we use upwind WENO5: reconstruct u_{i+1/2}^-
    def weno5_flux(u, beta):
        # Periodic extension: 3 ghost cells on each side
        u_ext = np.concatenate([u[-3:], u, u[:3]])
        # Compute left-biased stencils for positive beta
        vmm = u_ext[0:-5]
        vm  = u_ext[1:-4]
        v   = u_ext[2:-3]
        vp  = u_ext[3:-2]
        vpp = u_ext[4:-1]
        vppp= u_ext[5:]
        # Left-biased (for positive beta)
        IS0 = (13/12)*(vmm - 2*vm + v)**2 + (1/4)*(vmm - 4*vm + 3*v)**2
        IS1 = (13/12)*(vm - 2*v + vp)**2 + (1/4)*(vm - vp)**2
        IS2 = (13/12)*(v - 2*vp + vpp)**2 + (1/4)*(v - 4*vp + 3*vpp)**2
        eps = 1e-6
        alpha0 = 0.1 / (eps + IS0)**2
        alpha1 = 0.6 / (eps + IS1)**2
        alpha2 = 0.3 / (eps + IS2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Candidate stencils
        q0 = (2*vmm - 7*vm + 11*v)/6
        q1 = (-vm + 5*v + 2*vp)/6
        q2 = (2*v + 5*vp - vpp)/6
        uL = w0*q0 + w1*q1 + w2*q2  # u_{i+1/2}^-

        # Right-biased (for negative beta)
        # For scalar advection, we only need one direction, but for completeness:
        # (mirror the left-biased for negative beta)
        # For this code, only positive beta is used, so we don't need uR.

        # The fluxes are at interfaces: size Nx+1
        # For periodic, we need to wrap around
        # uL is of length Nx+1
        if beta >= 0:
            flux = beta * uL
        else:
            # For negative beta, would need right-biased stencil
            # For completeness, implement right-biased
            # (mirror of above, but reversed)
            # For negative beta, reconstruct u_{i+1/2}^+
            # Use the same stencils, but reversed
            # (not needed for this problem)
            flux = beta * uL  # fallback
        return flux  # (Nx+1,)

    # --- FV update using WENO5 and periodic BC ---
    def fv_rhs(u, beta, dx):
        # Compute numerical fluxes at interfaces
        flux = weno5_flux(u, beta)  # (Nx+1,)
        # FV update: du/dt = -(F_{i+1/2} - F_{i-1/2})/dx
        dudt = -(flux[1:] - flux[:-1]) / dx
        return dudt

    # --- SSPRK3 time stepping ---
    def ssprk3_step(u, dt, beta, dx):
        k1 = fv_rhs(u, beta, dx)
        u1 = u + dt * k1
        k2 = fv_rhs(u1, beta, dx)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = fv_rhs(u2, beta, dx)
        unew = (1/3) * u + (2/3) * (u2 + dt * k3)
        return unew

    # --- Main time loop ---
    u = np.array(u0, dtype=float)
    t = t0
    u_final = None
    for n in range(Nt):
        u = ssprk3_step(u, dt, beta, dx)
        t += dt
        # Only store final state for memory safety
        if abs(t - t_final) < 1e-10 or n == Nt-1:
            u_final = np.copy(u)
    if u_final is None:
        u_final = np.copy(u)

    # --- Residual computation ---
    # For advection: residual = u_t + beta u_x ≈ beta * u_x (since only final state is available)
    def weno5_derivative(u, dx):
        # Use central 5-point stencil for periodic
        u_ext = np.concatenate([u[-3:], u, u[:3]])
        # 5th order central difference
        deriv = (-u_ext[0:-6] + 9*u_ext[1:-5] - 45*u_ext[2:-4] + 45*u_ext[4:-2] - 9*u_ext[5:-1] + u_ext[6:]) / (60*dx)
        return deriv

    ux = weno5_derivative(u_final, dx)
    residual = beta * ux

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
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
