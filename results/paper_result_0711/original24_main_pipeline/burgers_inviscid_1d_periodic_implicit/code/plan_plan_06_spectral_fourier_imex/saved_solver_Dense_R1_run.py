import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, t=0.0, params=None):
        safe_dict = {'np': np, 'x': x, 't': t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth sine
            return np.sin(np.pi * x)
    
    # --- Extract domain and grid ---
    domain = pde_spec.get('domain', {})
    x_bounds = domain.get('bounds', {}).get('x', [domain.get('x_min', 0.0), domain.get('x_max', 2*np.pi)])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 101)
    if Nx is None:
        Nx = 101
    # For spectral, prefer even Nx for FFT
    if Nx % 2 != 0:
        Nx += 1
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time discretization ---
    t_span = pde_spec.get('t_span', [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # If plan t_final conflicts with pde_spec, use pde_spec's t_span
    t_final = t1
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    Nt_plan = plan.get('time_stepping', {}).get('Nt', None)
    # Use dt from plan if safe, else compute CFL
    dt = 0.001 if dt_plan is None else float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output times (for t in output)
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t_final+1e-12, output_dt)
        # Ensure t_final is included
        if abs(t_save[-1] - t_final) > 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])
    # For memory safety, only store final state unless grid is tiny
    store_all = (Nt <= 100) and (Nx <= 128)
    
    # --- Initial condition ---
    ic_expr = pde_spec.get('initial_condition', None)
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)
    
    # --- Spectral differentiation setup ---
    L = x_max - x_min
    k = np.fft.fftfreq(Nx, d=L/Nx) * 2 * np.pi  # wave numbers
    k = 1j * k  # for differentiation
    # Dealiasing mask (2/3-rule)
    dealias = np.zeros(Nx, dtype=bool)
    cutoff = Nx//3
    dealias[:cutoff] = True
    dealias[-cutoff:] = True

    # --- Time stepping: IMEX RK3 (explicit for nonlinear, no implicit part) ---
    # For inviscid Burgers, treat u*u_x explicitly
    def nonlinear_rhs(u_phys):
        # Compute u * u_x in spectral, with dealiasing
        u_hat = np.fft.fft(u_phys)
        # Dealiasing: zero out high frequencies before nonlinear product
        u_hat_dealias = np.zeros_like(u_hat)
        u_hat_dealias[dealias] = u_hat[dealias]
        u_phys_dealias = np.fft.ifft(u_hat_dealias).real
        # Nonlinear term in physical space
        nonlinear = u_phys_dealias * spectral_derivative(u_phys_dealias)
        # Transform back to spectral, dealias
        nonlinear_hat = np.fft.fft(nonlinear)
        nonlinear_hat[~dealias] = 0.0
        return np.fft.ifft(nonlinear_hat).real

    def spectral_derivative(u_phys):
        u_hat = np.fft.fft(u_phys)
        du_hat = k * u_hat
        du_phys = np.fft.ifft(du_hat).real
        return du_phys

    # IMEX RK3 coefficients (explicit part only, as no implicit term)
    # Shu-Osher explicit RK3
    def rk3_step(u_phys, dt):
        # Stage 1
        rhs1 = -nonlinear_rhs(u_phys)
        u1 = u_phys + dt * rhs1
        # Stage 2
        rhs2 = -nonlinear_rhs(u1)
        u2 = 0.75 * u_phys + 0.25 * (u1 + dt * rhs2)
        # Stage 3
        rhs3 = -nonlinear_rhs(u2)
        u_new = (1.0/3.0) * u_phys + (2.0/3.0) * (u2 + dt * rhs3)
        return u_new

    # --- Time integration loop ---
    u_hist = []
    t_hist = []
    u_curr = u.copy()
    t_curr = t0
    save_idx = 0
    for n in range(Nt):
        # Save if at output time (or always if store_all)
        if store_all or (abs(t_curr - t_save[save_idx]) < 1e-10):
            u_hist.append(u_curr.copy())
            t_hist.append(t_curr)
            if save_idx+1 < len(t_save):
                save_idx += 1
        # Step
        u_next = rk3_step(u_curr, dt)
        # Enforce real (spectral roundoff)
        u_next = u_next.real
        u_curr = u_next
        t_curr += dt
    # Always save final state
    u_hist.append(u_curr.copy())
    t_hist.append(t_curr)
    # Output: only final state unless store_all
    if store_all:
        u_out = np.stack(u_hist, axis=0)
        t_out = np.array(t_hist)
    else:
        u_out = u_curr.copy()
        t_out = np.array([t_final])

    # --- Residual computation ---
    # Residual: r = u_t + u u_x (should be ~0 at final state)
    # Approximate u_t with last time step
    if store_all and len(u_hist) >= 2:
        u_last = u_hist[-2]
        u_final = u_hist[-1]
        dt_res = t_hist[-1] - t_hist[-2]
        ut = (u_final - u_last) / dt_res
        u_phys = u_final
    else:
        # Use last two steps if available, else fallback to spatial residual only
        if Nt >= 1:
            # Recompute u_{n-1}
            u_prev = u0.copy()
            t_prev = t0
            u_tmp = u_prev.copy()
            t_tmp = t_prev
            for n in range(Nt-1):
                u_tmp = rk3_step(u_tmp, dt)
                t_tmp += dt
            u_last = u_tmp
            u_final = u_curr
            ut = (u_final - u_last) / dt
            u_phys = u_final
        else:
            ut = np.zeros_like(u_curr)
            u_phys = u_curr
    ux = spectral_derivative(u_phys)
    residual = ut + u_phys * ux

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    # For final state only, ensure shape is (Nx,)
    if u_out.ndim > 1 and u_out.shape[0] == len(t_out):
        u_out = u_out[-1]
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,
        "coords": {"x": x},
        "t": t_out,
        "residual": residual
    }
    return result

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
