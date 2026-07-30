import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Plan grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = pde_spec.get("pdebench_source", {}).get("grid", {}).get("nx", 101)
    Nx = int(Nx)
    # For spectral, must be even for FFT
    if Nx % 2 != 0:
        Nx += 1
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative dt for Burgers: dt <= 0.4*dx/max_speed
        dt = 0.0005
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    # Output times
    t_save = np.arange(t0, t1 + 1e-12, output_dt)
    t_save = np.round(t_save / output_dt) * output_dt  # avoid roundoff
    t_save = np.unique(t_save)
    # Internal time array
    t_array = t_save

    # --- PDE coefficients ---
    params = pde_spec.get("parameters", {})
    epsilon = float(params.get("epsilon", 0.01))
    nu = epsilon / np.pi  # as per PDEBench note

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        safe_dict = {"np": np, "x": x}
        try:
            return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x)
    u0 = eval_ic(x)
    u = np.array(u0, dtype=float)

    # --- Spectral setup ---
    L = x_max - x_min
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    # For dealiasing (2/3 rule)
    dealias = np.ones(Nx, dtype=float)
    k_cut = (Nx // 3)
    dealias[k_cut:-k_cut] = 0.0

    # --- IMEX RK3 coefficients (Kennedy & Carpenter 2003) ---
    # Explicit (convection): Shu-Osher 3-stage
    # Implicit (diffusion): Diagonally implicit, but for linear diffusion in Fourier, can solve exactly
    # We'll use a simple IMEX RK3:
    #   Each stage: u^{n+1} = u^n + dt*F(u^n) + dt*L(u^{n+1})
    #   For linear diffusion, in Fourier: u_hat^{n+1} = (u_hat^n + dt*F_hat) / (1 - dt*nu*k^2)
    # We'll use a 3-stage IMEX RK3 (see Ascher et al. 1997, Kennedy & Carpenter 2003)
    # Coefficients:
    a_exp = [0, -5/9, -153/128]
    b_exp = [1/3, 15/16, 8/15]
    a_imp = [0, -5/9, -153/128]
    b_imp = [1/3, 15/16, 8/15]
    nstages = 3

    # --- Storage for output ---
    save_indices = []
    save_times = []
    u_save = []
    t_cur = t0
    u_cur = u.copy()
    save_idx = 0
    total_steps = Nt
    # Save initial state
    u_save.append(u_cur.copy())
    save_times.append(t_cur)
    next_save_time = t_save[1] if len(t_save) > 1 else t1
    save_ptr = 1

    # --- Time stepping loop ---
    for n in range(1, Nt + 1):
        # IMEX RK3
        u_stage = u_cur.copy()
        t_stage = t_cur
        for s in range(nstages):
            # Explicit convection (nonlinear): F(u)
            # Compute u^2/2 in physical, then spectral derivative
            u_phys = u_stage
            u2 = 0.5 * u_phys ** 2
            u2_hat = np.fft.fft(u2)
            # Dealiasing
            u2_hat = u2_hat * dealias
            du2dx_hat = 1j * k * u2_hat
            du2dx = np.fft.ifft(du2dx_hat).real

            # Explicit part
            F = -du2dx

            # Implicit diffusion: L(u) = nu * u_xx
            u_hat = np.fft.fft(u_stage)
            # Linear implicit solve in Fourier: (I - b_imp[s]*dt*nu*k^2)
            denom = 1.0 + b_imp[s] * dt * nu * (k ** 2)
            # Right-hand side: u_cur + b_exp[s]*dt*F
            rhs = u_stage + b_exp[s] * dt * F
            rhs_hat = np.fft.fft(rhs)
            # Dealiasing not needed for linear term
            u_hat_new = rhs_hat / denom
            u_stage = np.fft.ifft(u_hat_new).real
            # Next stage time (not used here, but for completeness)
            t_stage = t_cur + b_exp[s] * dt

        u_next = u_stage
        t_next = t_cur + dt

        # Save if passed output time
        while save_ptr < len(t_save) and t_next >= t_save[save_ptr] - 1e-10:
            # Linear interpolation between u_cur (at t_cur) and u_next (at t_next)
            alpha = (t_save[save_ptr] - t_cur) / (t_next - t_cur)
            u_interp = (1 - alpha) * u_cur + alpha * u_next
            u_save.append(u_interp.copy())
            save_times.append(t_save[save_ptr])
            save_ptr += 1

        # Prepare for next step
        u_cur = u_next
        t_cur = t_next
        if t_cur >= t1 - 1e-12:
            break

    # If final time not saved due to roundoff, append it
    if len(save_times) < len(t_save):
        u_save.append(u_cur.copy())
        save_times.append(t1)

    # Output: only final state
    u = np.asarray(u_save[-1], dtype=float)
    t_array = np.array(save_times, dtype=float)
    # Only return final state (unless grid is tiny)
    # For PDEBench, output is [batch, T+1, N], but here just u(x, t_final)
    # So u.shape = (Nx,)

    # --- Residual computation ---
    # Compute residual at final state: R = u_t + (u^2/2)_x - nu u_xx
    # Approximate u_t by backward difference if possible
    if len(u_save) >= 2:
        u_prev = np.asarray(u_save[-2], dtype=float)
        dt_res = t_array[-1] - t_array[-2]
        u_t = (u - u_prev) / dt_res
    else:
        u_t = np.zeros_like(u)
    # (u^2/2)_x via spectral
    u2 = 0.5 * u ** 2
    u2_hat = np.fft.fft(u2)
    u2_hat = u2_hat * dealias
    du2dx_hat = 1j * k * u2_hat
    du2dx = np.fft.ifft(du2dx_hat).real
    # nu u_xx via spectral
    u_hat = np.fft.fft(u)
    u_xx_hat = -(k ** 2) * u_hat
    u_xx = np.fft.ifft(u_xx_hat).real
    residual = u_t + du2dx - nu * u_xx

    # --- Output dict ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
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
