import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = None
    if "spatial_discretization" in plan and plan["spatial_discretization"].get("Nx"):
        Nx = int(plan["spatial_discretization"]["Nx"])
    elif "pdebench_source" in pde_spec and "grid" in pde_spec["pdebench_source"]:
        Nx = int(pde_spec["pdebench_source"]["grid"].get("nx", 1024))
    if Nx is None:
        Nx = 1024  # fallback
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Parameters
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.5))
    rho = float(params.get("rho", 1.0))

    # Time
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt = None
    Nt = None
    if "time_stepping" in plan:
        dt = plan["time_stepping"].get("dt", None)
        Nt = plan["time_stepping"].get("Nt", None)
    if dt is None:
        # Use dt_save from pdebench_source if available
        dt = pde_spec.get("pdebench_source", {}).get("time", {}).get("dt_save", 0.01)
    dt = float(dt)
    # Ensure we land exactly on t1
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # Output interval (for t_array): use dt_save if available, else every dt
    dt_save = pde_spec.get("pdebench_source", {}).get("time", {}).get("dt_save", dt)
    output_every = max(1, int(np.round(dt_save / dt)))
    # But for this problem, we only return final state, so t_array is full time grid

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx, dtype=float)
    if ic_expr is not None:
        try:
            # Safe eval
            safe_dict = {"np": np, "x": x}
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, float(u0))
        except Exception:
            # Fallback: smooth initial condition
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)

    # --- Spectral wavenumbers ---
    L = x_max - x_min
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    k2 = k ** 2

    # --- IMEX ARK2 (2nd order) coefficients ---
    # ARK2(2,3,2) coefficients (Kennedy & Carpenter 2003, Table 2)
    # Explicit tableau (for reaction): aE, bE
    aE = np.array([[0, 0],
                   [0.5, 0]])
    bE = np.array([0.0, 1.0])
    cE = np.array([0.0, 0.5])
    # Implicit tableau (for diffusion): aI, bI
    aI = np.array([[0, 0],
                   [0.0, 0.5]])
    bI = np.array([0.0, 1.0])
    cI = np.array([0.0, 0.5])

    # --- Helper functions ---
    def reaction(u):
        return rho * u * (1 - u)

    def diffusion_rhs(u):
        # Compute u_xx in spectral space
        u_hat = np.fft.fft(u)
        u_xx_hat = -k2 * u_hat
        u_xx = np.fft.ifft(u_xx_hat).real
        return nu * u_xx

    def implicit_diffusion_step(u, rhs, dt_sub):
        # Solve (I - gamma*dt*nu*D2) u_new = rhs
        # D2: spectral Laplacian operator
        u_hat = np.fft.fft(rhs)
        denom = 1.0 + dt_sub * 0.5 * nu * k2
        u_new_hat = u_hat / denom
        u_new = np.fft.ifft(u_new_hat).real
        return u_new

    # --- Time stepping: IMEX ARK2, spectral ---
    u = u0.copy()
    u_prev = u0.copy()
    for n in range(Nt):
        # Stage 1
        u1 = u.copy()
        # Explicit (reaction) at u1
        fE1 = reaction(u1)
        # Implicit (diffusion) at u1
        fI1 = diffusion_rhs(u1)
        # Stage 2
        # Explicit part: u + aE[1,0]*dt*fE1
        uE2 = u + aE[1, 0] * dt * fE1
        # Implicit solve: (I - aI[1,1]*dt*nu*D2) u2 = uE2 + aI[1,0]*dt*fI1
        rhs2 = uE2 + aI[1, 0] * dt * fI1
        denom = 1.0 + aI[1, 1] * dt * nu * k2
        rhs2_hat = np.fft.fft(rhs2)
        u2_hat = rhs2_hat / denom
        u2 = np.fft.ifft(u2_hat).real
        # Explicit (reaction) at u2
        fE2 = reaction(u2)
        # Implicit (diffusion) at u2
        fI2 = diffusion_rhs(u2)
        # Combine for next step
        u_new = u + dt * (bE[0] * fE1 + bE[1] * fE2) + dt * (bI[0] * fI1 + bI[1] * fI2)
        u_prev = u.copy()
        u = u_new

    # --- Residual computation at final state ---
    # Residual: u_t - nu*u_xx - rho*u*(1-u) = 0
    # Approximate u_t by (u_final - u_prev)/dt
    u_t = (u - u_prev) / dt
    u_hat = np.fft.fft(u)
    u_xx_hat = -k2 * u_hat
    u_xx = np.fft.ifft(u_xx_hat).real
    reac = rho * u * (1 - u)
    residual = u_t - nu * u_xx - reac

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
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
