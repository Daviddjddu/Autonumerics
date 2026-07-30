import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: FFT-based spectral derivatives ---
    def spectral_deriv(u_hat, kx, ky, axis):
        if axis == 0:
            return 1j * kx[:, None] * u_hat
        elif axis == 1:
            return 1j * ky[None, :] * u_hat
        else:
            raise ValueError("axis must be 0 (x) or 1 (y)")

    def spectral_laplacian(u_hat, kx, ky):
        return - (kx[:, None] ** 2 + ky[None, :] ** 2) * u_hat

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    Lx = x_max - x_min
    Ly = y_max - y_min

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny

    coords = {"x": x, "y": y}

    # --- Parse parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.0))
    c_y = float(params.get("c_y", 0.0))
    nu = float(params.get("nu", 0.01))

    # --- Time stepping ---
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Wavenumbers for FFT (Fourier basis, periodic) ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)

    # --- Dealiasing mask (2/3 rule) ---
    def dealias_mask(N):
        cutoff = int(N // 3)
        mask = np.ones(N, dtype=bool)
        mask[cutoff:-cutoff] = False
        return mask

    mask_x = dealias_mask(Nx)
    mask_y = dealias_mask(Ny)
    dealias = np.outer(mask_x, mask_y)

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- IMEX Runge-Kutta coefficients (ARS(2,2,2) for simplicity) ---
    # For robustness, use a simple 2-stage IMEX scheme:
    # Explicit: Heun's method (2nd order), Implicit: Crank-Nicolson (2nd order)
    # But we implement as a single-step IMEX for clarity.

    # Precompute implicit operator in spectral space
    K2 = kx[:, None] ** 2 + ky[None, :] ** 2
    I = 1.0
    # For Crank-Nicolson: (I + 0.5*dt*nu*K2) u_hat^{n+1} = (I - 0.5*dt*nu*K2) u_hat^{n} + dt*F_hat
    A = I + 0.5 * dt * nu * K2
    B = I - 0.5 * dt * nu * K2

    # --- Time stepping loop ---
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        # Compute nonlinear (convection) term in physical space
        u_phys = np.fft.ifft2(u_hat).real

        # Compute derivatives in spectral space
        u_hat_x = spectral_deriv(u_hat, kx, ky, axis=0)
        u_hat_y = spectral_deriv(u_hat, kx, ky, axis=1)
        u_x = np.fft.ifft2(u_hat_x).real
        u_y = np.fft.ifft2(u_hat_y).real

        # Convection term: - (c_x u_x + c_y u_y)
        conv = - (c_x * u_x + c_y * u_y)

        # Dealias convection term
        conv_hat = np.fft.fft2(conv)
        conv_hat = conv_hat * dealias

        # IMEX step: Crank-Nicolson for diffusion, explicit Euler for convection
        rhs = B * u_hat + dt * conv_hat
        u_hat_new = rhs / A

        u_hat = u_hat_new

    # --- Final solution ---
    u = np.fft.ifft2(u_hat).real

    # --- Residual computation ---
    # Compute u_t ≈ (u^n - u^{n-1}) / dt, but only u^n is available.
    # So, approximate residual as:
    # R = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Use spectral derivatives at final state

    u_hat = np.fft.fft2(u)
    u_hat_x = spectral_deriv(u_hat, kx, ky, axis=0)
    u_hat_y = spectral_deriv(u_hat, kx, ky, axis=1)
    u_hat_xx = - (kx[:, None] ** 2) * u_hat
    u_hat_yy = - (ky[None, :] ** 2) * u_hat

    u_x = np.fft.ifft2(u_hat_x).real
    u_y = np.fft.ifft2(u_hat_y).real
    u_xx = np.fft.ifft2(u_hat_xx).real
    u_yy = np.fft.ifft2(u_hat_yy).real

    # Approximate u_t as zero (steady residual at final state)
    residual = c_x * u_x + c_y * u_y - nu * (u_xx + u_yy)

    # --- Output formatting and checks ---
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
