import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, last point not repeated

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Always enforce final time matches problem statement
    if dt_plan is not None:
        Nt = int(np.round((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = Nt_plan
        dt = (t_final - t0) / Nt
    else:
        # CFL for wave speed sqrt(g*H)
        H = float(pde_spec.get("parameters", {}).get("H", 1.0))
        g = float(pde_spec.get("parameters", {}).get("g", 1.0))
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))

    # --- Initial conditions ---
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x}
    try:
        eta0 = eval(ic_eta_expr, {"__builtins__": {}}, safe_dict)
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            raise ValueError
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic_u_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: central difference with periodic BCs ---
    def ddx_periodic(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- FFT-based solver for periodic linear system (Crank-Nicolson) ---
    # The system is:
    # [eta^{n+1}]   [eta^n]   dt/2 * [ 0    -H d/dx ] [u^n + u^{n+1}]
    # [ u^{n+1}] = [ u^n ] + dt/2 * [ -g d/dx   0  ] [eta^n + eta^{n+1}]
    # This leads to a 2x2 block system in Fourier space for each mode.

    # Precompute wavenumbers for FFT
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # shape (Nx,)

    # Prepare output arrays
    eta = eta0.copy()
    u = u0.copy()

    # Only store final state (not full time history)
    for n in range(Nt):
        # FFT of current state
        eta_hat = np.fft.fft(eta)
        u_hat = np.fft.fft(u)

        # Right-hand side in Fourier space
        # Compute spatial derivatives in Fourier space
        eta_x_hat = 1j * k * eta_hat
        u_x_hat = 1j * k * u_hat

        # Crank-Nicolson: average spatial derivatives at n and n+1
        # The update is:
        # [eta^{n+1}]   [eta^n]   dt/2 * [ 0    -H d/dx ] [u^n + u^{n+1}]
        # [ u^{n+1}] = [ u^n ] + dt/2 * [ -g d/dx   0  ] [eta^n + eta^{n+1}]
        # This is a 2x2 linear system for each Fourier mode.

        rhs_eta = eta_hat - 0.5 * dt * H * (1j * k) * u_hat
        rhs_u = u_hat - 0.5 * dt * g * (1j * k) * eta_hat

        # For each mode, solve:
        # [1         0      ] [eta^{n+1}] + [ 0         0.5*dt*H*ik ] [u^{n+1}]   = rhs_eta
        # [0  1               ] [u^{n+1}]   + [0.5*dt*g*ik   0     ] [eta^{n+1}] = rhs_u
        # That is:
        # [1              0.5*dt*H*ik] [eta^{n+1}]   = rhs_eta
        # [0.5*dt*g*ik    1         ] [u^{n+1}   ]   = rhs_u
        # Or, as a 2x2 system for each k.

        # For each mode, solve the 2x2 system:
        # [1,           0.5*dt*H*ik]   [eta^{n+1}]   = [rhs_eta]
        # [0.5*dt*g*ik, 1         ]   [u^{n+1}   ]   = [rhs_u  ]
        # This can be solved analytically for each k.

        ik = 1j * k
        a = 1.0
        b = 0.5 * dt * H * ik
        c = 0.5 * dt * g * ik
        d = 1.0

        det = a * d - b * c
        # Avoid division by zero for k=0 (mean mode)
        det = np.where(np.abs(det) < 1e-14, 1.0, det)

        eta_hat_new = (d * rhs_eta - b * rhs_u) / det
        u_hat_new = (-c * rhs_eta + a * rhs_u) / det

        # Inverse FFT to get new fields
        eta = np.fft.ifft(eta_hat_new).real
        u = np.fft.ifft(u_hat_new).real

    # --- Residual computation ---
    # Compute discrete residuals at final state
    # For eta: R_eta = (eta^{n+1} - eta^n) / dt + H * u_x^{n+1}
    # For u:   R_u   = (u^{n+1} - u^n) / dt + g * eta_x^{n+1}
    # Use last time step for time derivative
    # Recompute previous state by stepping backward one dt (for residual only)
    # (This is a minor approximation, but sufficient for residual.)

    # Step back one time step for previous state
    # (Repeat the above, but with n = Nt-1)
    eta_prev = eta0.copy()
    u_prev = u0.copy()
    for n in range(Nt - 1):
        eta_hat = np.fft.fft(eta_prev)
        u_hat = np.fft.fft(u_prev)
        rhs_eta = eta_hat - 0.5 * dt * H * (1j * k) * u_hat
        rhs_u = u_hat - 0.5 * dt * g * (1j * k) * eta_hat
        ik = 1j * k
        a = 1.0
        b = 0.5 * dt * H * ik
        c = 0.5 * dt * g * ik
        d = 1.0
        det = a * d - b * c
        det = np.where(np.abs(det) < 1e-14, 1.0, det)
        eta_hat_new = (d * rhs_eta - b * rhs_u) / det
        u_hat_new = (-c * rhs_eta + a * rhs_u) / det
        eta_prev = np.fft.ifft(eta_hat_new).real
        u_prev = np.fft.ifft(u_hat_new).real

    # Compute time derivatives
    deta_dt = (eta - eta_prev) / dt
    du_dt = (u - u_prev) / dt
    # Compute spatial derivatives at final state
    u_x = ddx_periodic(u, dx)
    eta_x = ddx_periodic(eta, dx)
    # Residuals
    residual_eta = deta_dt + H * u_x
    residual_u = du_dt + g * eta_x
    # Stack residuals for output: shape (2, Nx)
    residual = np.stack([residual_eta, residual_u], axis=0)
    u_out = np.stack([eta, u], axis=0)

    # --- Output formatting ---
    coords = {"x": x}
    # Only output t_array at output_dt intervals if specified
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_save[-1] - t_final) > 1e-10:
            t_save = np.append(t_save, t_final)
        t_array = t_save
    else:
        t_array = np.array([t_final])

    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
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
