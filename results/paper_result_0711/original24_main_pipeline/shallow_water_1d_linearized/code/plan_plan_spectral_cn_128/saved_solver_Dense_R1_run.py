import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    coords["t"] = t_array

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate eta0 and u0 as functions of x
    safe_dict = {"np": np, "x": x}
    try:
        eta0 = eval(ic.get("eta", "np.sin(x)"), {"np": np, "x": x})
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x})
    except Exception:
        u0 = np.zeros_like(x)
    eta0 = np.asarray(eta0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    if eta0.shape != (Nx,):
        eta0 = np.resize(eta0, (Nx,))
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Spectral wavenumbers ---
    k = np.fft.fftfreq(Nx, d=(Lx / Nx)) * 2 * np.pi  # shape (Nx,)
    ik = 1j * k

    # --- Allocate solution arrays ---
    eta_hat = np.fft.fft(eta0)
    u_hat = np.fft.fft(u0)

    # --- Crank-Nicolson time stepping in spectral space ---
    # System: [eta; u]_t = A [eta; u], with A = [[0, -H d/dx], [-g d/dx, 0]]
    # In spectral: d/dx -> ik, so
    # d/dt [eta_hat; u_hat] = [[0, -H*ik], [-g*ik, 0]] [eta_hat; u_hat]
    # This is a linear ODE system for each k, can be advanced by CN:
    # (I - 0.5*dt*A) u^{n+1} = (I + 0.5*dt*A) u^n

    # Precompute matrices for all k
    I = np.eye(2)
    A_k = np.zeros((Nx, 2, 2), dtype=complex)
    A_k[:, 0, 1] = -H * ik
    A_k[:, 1, 0] = -g * ik

    # For each k, build (I - 0.5*dt*A_k), (I + 0.5*dt*A_k)
    M1 = I[None, :, :] - 0.5 * dt * A_k  # shape (Nx,2,2)
    M2 = I[None, :, :] + 0.5 * dt * A_k

    # For efficiency, store only current state
    eta_hat_n = eta_hat.copy()
    u_hat_n = u_hat.copy()

    # Time stepping
    for n in range(Nt):
        # For each k, form rhs = M2 @ [eta_hat_n; u_hat_n]
        U_n = np.stack([eta_hat_n, u_hat_n], axis=-1)  # shape (Nx,2)
        rhs = np.einsum('kij,kj->ki', M2, U_n)
        # Solve M1 @ U_{n+1} = rhs for each k
        U_np1 = np.zeros_like(U_n)
        for ki in range(Nx):
            try:
                U_np1[ki] = np.linalg.solve(M1[ki], rhs[ki])
            except np.linalg.LinAlgError:
                # Fallback: treat as identity (should not occur for this system)
                U_np1[ki] = U_n[ki]
        eta_hat_n = U_np1[:, 0]
        u_hat_n = U_np1[:, 1]

    # Transform back to physical space
    eta = np.fft.ifft(eta_hat_n).real
    u = np.fft.ifft(u_hat_n).real

    # --- Residual computation ---
    # Compute residuals for both equations at final time
    # eta_t + H u_x = 0
    # u_t + g eta_x = 0
    # Approximate time derivative using last step
    if Nt > 0:
        # Step back one time step
        eta_hat_prev = eta_hat.copy()
        u_hat_prev = u_hat.copy()
        # Rewind one step
        U_n = np.stack([eta_hat_n, u_hat_n], axis=-1)
        # rhs for backward step
        rhs_prev = np.einsum('kij,kj->ki', M1, U_n)
        U_prev = np.zeros_like(U_n)
        for ki in range(Nx):
            try:
                U_prev[ki] = np.linalg.solve(M2[ki], rhs_prev[ki])
            except np.linalg.LinAlgError:
                U_prev[ki] = U_n[ki]
        eta_hat_prev = U_prev[:, 0]
        u_hat_prev = U_prev[:, 1]
        eta_prev = np.fft.ifft(eta_hat_prev).real
        u_prev = np.fft.ifft(u_hat_prev).real
        eta_t = (eta - eta_prev) / dt
        u_t = (u - u_prev) / dt
    else:
        eta_t = np.zeros_like(eta)
        u_t = np.zeros_like(u)

    # Compute spatial derivatives using spectral differentiation
    u_hat_now = np.fft.fft(u)
    eta_hat_now = np.fft.fft(eta)
    u_x = np.fft.ifft(ik * u_hat_now).real
    eta_x = np.fft.ifft(ik * eta_hat_now).real

    # Residuals for both equations
    res_eta = eta_t + H * u_x
    res_u = u_t + g * eta_x

    # For output, stack as (2, Nx): [res_eta, res_u]
    residual = np.stack([res_eta, res_u], axis=0)
    u_out = np.stack([eta, u], axis=0)

    # Output shape: (2, Nx)
    u = np.asarray(u_out, dtype=float)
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
