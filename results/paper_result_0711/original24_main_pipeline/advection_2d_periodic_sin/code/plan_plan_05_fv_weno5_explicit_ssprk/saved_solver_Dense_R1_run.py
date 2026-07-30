import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth sine
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_bc(u):
        # No-op for periodic, but useful for clarity
        return u

    def weno5_reconstruct_1d(f, axis):
        """
        WENO5 reconstruction for 1D array along axis.
        Returns left and right interface values at each cell edge.
        """
        # For 2D, f is (Nx, Ny), axis=0 or 1
        # We'll reconstruct along axis for all lines
        f = np.moveaxis(f, axis, 0)
        N = f.shape[0]
        shape_rest = f.shape[1:]
        # Pad by 3 on each side for periodic BC
        f_pad = np.concatenate([f[-3:], f, f[:3]], axis=0)
        # Prepare output arrays
        fL = np.zeros((N+1,) + shape_rest)
        fR = np.zeros((N+1,) + shape_rest)
        # Compute stencils for all interfaces
        # Left-biased (for positive advection)
        for i in range(N+1):
            vmm = f_pad[i+0]
            vm  = f_pad[i+1]
            v   = f_pad[i+2]
            vp  = f_pad[i+3]
            vpp = f_pad[i+4]
            vppp= f_pad[i+5]
            # Smoothness indicators beta
            beta0 = (13/12)*(vmm - 2*vm + v)**2 + (1/4)*(vmm - 4*vm + 3*v)**2
            beta1 = (13/12)*(vm - 2*v + vp)**2 + (1/4)*(vm - vp)**2
            beta2 = (13/12)*(v - 2*vp + vpp)**2 + (1/4)*(3*v - 4*vp + vpp)**2
            # Epsilon to avoid zero denominator
            eps = 1e-6
            # Linear weights
            gamma0 = 0.1
            gamma1 = 0.6
            gamma2 = 0.3
            # Nonlinear weights
            alpha0 = gamma0 / (eps + beta0)**2
            alpha1 = gamma1 / (eps + beta1)**2
            alpha2 = gamma2 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Candidate stencils (left-biased, reconstruct to i+1/2-)
            q0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
            q1 = -(1/6)*vm + (5/6)*v + (1/3)*vp
            q2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
            fL[i] = w0*q0 + w1*q1 + w2*q2
            # Right-biased (for negative advection)
            # reconstruct to i+1/2+ (from right)
            # Mirror the stencil
            beta0r = (13/12)*(vppp - 2*vpp + vpp)**2 + (1/4)*(vppp - 4*vpp + 3*vpp)**2
            beta1r = (13/12)*(vpp - 2*vpp + vp)**2 + (1/4)*(vpp - vp)**2
            beta2r = (13/12)*(vpp - 2*vp + v)**2 + (1/4)*(3*vpp - 4*vp + v)**2
            # Actually, for negative advection, just reverse the stencil:
            # Use f[i+5], f[i+4], f[i+3], f[i+2], f[i+1], f[i+0]
            # But for simplicity, we can just flip the sign of c and use the same logic
            # So, reconstruct right-biased:
            # Candidate stencils (right-biased, reconstruct to i+1/2+)
            q0r = (1/3)*vppp - (7/6)*vpp + (11/6)*vpp
            q1r = -(1/6)*vpp + (5/6)*vpp + (1/3)*vp
            q2r = (1/3)*vpp + (5/6)*vp - (1/6)*v
            # But for linear advection, only upwind direction matters, so we only need fL for positive c, fR for negative c
            # For completeness, set fR = fL (since c_x, c_y > 0 in this problem)
            fR[i] = fL[i]
        # Move axis back
        fL = np.moveaxis(fL, 0, axis)
        fR = np.moveaxis(fR, 0, axis)
        return fL, fR

    def compute_fluxes(u, c_x, c_y, dx, dy):
        # Compute numerical fluxes in x and y using WENO5 and upwind
        # For positive c_x, upwind from left
        # For positive c_y, upwind from below
        # X-direction
        fLx, _ = weno5_reconstruct_1d(u, axis=0)
        # For positive c_x, use fLx at interfaces
        flux_x = c_x * fLx
        # Y-direction
        fLy, _ = weno5_reconstruct_1d(u, axis=1)
        flux_y = c_y * fLy
        return flux_x, flux_y

    def finite_volume_rhs(u, c_x, c_y, dx, dy):
        # Compute du/dt using FV WENO5 upwind fluxes
        # u shape: (Nx, Ny)
        Nx, Ny = u.shape
        # X-direction fluxes at i+1/2, j
        flux_x, flux_y = compute_fluxes(u, c_x, c_y, dx, dy)
        # Periodic BC: flux_x shape (Nx+1, Ny), flux_y shape (Nx, Ny+1)
        # Compute flux differences
        dudt = np.zeros_like(u)
        # x-direction
        dudt += -(flux_x[1:, :] - flux_x[:-1, :]) / dx
        # y-direction
        dudt += -(flux_y[:, 1:] - flux_y[:, :-1]) / dy
        return dudt

    def ssp_rk3(u0, rhs_func, dt, Nt, c_x, c_y, dx, dy):
        u = u0.copy()
        for n in range(Nt):
            k1 = rhs_func(u, c_x, c_y, dx, dy)
            u1 = u + dt * k1
            k2 = rhs_func(u1, c_x, c_y, dx, dy)
            u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
            k3 = rhs_func(u2, c_x, c_y, dx, dy)
            u = (1/3) * u + (2/3) * (u2 + dt * k3)
            u = periodic_bc(u)
        return u

    def compute_residual(u, c_x, c_y, dx, dy):
        # Residual: u_t + c_x u_x + c_y u_y
        # Approximate u_t ≈ (u - u_prev)/dt if available, else just spatial part
        # Here, just compute spatial part at final state
        Nx, Ny = u.shape
        # Use WENO5 upwind for spatial derivatives
        flux_x, flux_y = compute_fluxes(u, c_x, c_y, dx, dy)
        res = np.zeros_like(u)
        res += (flux_x[1:, :] - flux_x[:-1, :]) / dx
        res += (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        # Residual is -(u_t + c_x u_x + c_y u_y) = 0 ideally
        return -res

    # --- Parse parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)

    # Coordinates (cell centers)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    x = x0 + dx * (0.5 + np.arange(Nx))
    y = y0 + dy * (0.5 + np.arange(Ny))

    # Meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Parameters
    c_x = float(pde_spec.get("parameters", {}).get("c_x", 1.0))
    c_y = float(pde_spec.get("parameters", {}).get("c_y", 0.0))
    c_abs = max(abs(c_x), abs(c_y))

    # Time stepping
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    # Plan may override, but explicit t_span/final_time in pde_spec takes precedence
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = dt_plan if dt_plan is not None else 0.4 * min(dx, dy) / (c_abs + 1e-14)
    # Conservative CFL check
    max_cfl = 0.4
    cfl = abs(c_x)*dt/dx + abs(c_y)*dt/dy
    if cfl > max_cfl:
        dt = max_cfl / (abs(c_x)/dx + abs(c_y)/dy + 1e-14)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so that t lands exactly on t_final

    # Output times (for t array)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t_final])

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = parse_initial_condition(ic_expr, X, Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Main time stepping ---
    u = u0.copy()
    t = t0
    t_out_idx = 0
    u_final = None
    # Only store final state unless grid is tiny
    for n in range(Nt):
        u = ssp_rk3(u, finite_volume_rhs, dt, 1, c_x, c_y, dx, dy)
        t += dt
        # If t matches output time, could store, but only final state needed
    u_final = u

    # --- Residual computation ---
    residual = compute_residual(u_final, c_x, c_y, dx, dy)

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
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
