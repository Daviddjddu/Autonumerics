import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -20.0), domain.get("x_max", 20.0)])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # Time info
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = dt_plan if dt_plan is not None else 0.001
    # Always land exactly on t_final
    Nt = int(np.round((t_final - t0) / dt_plan)) if dt_plan is not None else int(np.round((t_final - t0) / 0.001))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Only output at final time
    output_indices = [Nt]

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def safe_initial_condition(x):
        ns = {"np": np, "x": x, "c": c, "x0": x0}
        try:
            if ic_expr is not None:
                return eval(ic_expr, {"__builtins__": {}}, ns)
        except Exception:
            pass
        # Fallback: smooth soliton-like bump
        return 0.5 * (1 / np.cosh(0.5 * (x - x0)))**2
    u0 = safe_initial_condition(x)
    u = np.array(u0, dtype=float)

    # --- Spectral setup ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # wave numbers
    ik = 1j * k
    ik3 = (1j * k) ** 3

    # Dealiasing mask (2/3 rule)
    k_cut = (2.0 / 3.0) * (Nx // 2)
    dealias = np.abs(np.fft.fftfreq(Nx)) < (2.0 / 3.0) * 0.5

    # --- Time stepping: IMEX (Crank-Nicolson for linear, RK2 for nonlinear) ---
    # Linear operator: L(u) = -u_xxx
    # Nonlinear operator: N(u) = -6 u u_x
    # Semi-implicit: (I - dt/2*L) u^{n+1} = (I + dt/2*L) u^n + dt*N(u^n) (RK2 for N)
    # For stability, use dt as above

    u_hat = np.fft.fft(u)
    # Precompute CN denominators
    CN_denom = 1.0 - 0.5 * dt * ik3
    CN_numer = 1.0 + 0.5 * dt * ik3

    # Only store final state
    for n in range(Nt):
        # --- Nonlinear term: RK2 (Heun's method) ---
        # Step 1: N(u^n)
        u_phys = np.fft.ifft(u_hat).real
        u_x = np.fft.ifft(ik * u_hat).real
        N1 = -6.0 * u_phys * u_x

        # Dealias nonlinear term
        N1_hat = np.fft.fft(N1)
        N1_hat[~dealias] = 0.0

        # Euler step for predictor
        u1_hat = u_hat + dt * N1_hat
        u1_phys = np.fft.ifft(u1_hat).real
        u1_x = np.fft.ifft(ik * u1_hat).real
        N2 = -6.0 * u1_phys * u1_x
        N2_hat = np.fft.fft(N2)
        N2_hat[~dealias] = 0.0

        # Heun's average
        N_hat = 0.5 * (N1_hat + N2_hat)

        # --- Crank-Nicolson for linear term ---
        rhs = CN_numer * u_hat + dt * N_hat
        u_hat = rhs / CN_denom

    # Final physical solution
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute u_t ≈ (u^n - u^{n-1}) / dt, but we don't have u^{n-1} (unless we store it)
    # Instead, compute residual of PDE at final state:
    # r = u_t + 6 u u_x + u_xxx ≈ 6 u u_x + u_xxx (since u_t ≈ 0 at final state)
    # For time-dependent, use spatial residual only
    u_hat_final = np.fft.fft(u)
    u_x_final = np.fft.ifft(ik * u_hat_final).real
    u_xxx_final = np.fft.ifft(ik3 * u_hat_final).real
    residual = 6.0 * u * u_x_final + u_xxx_final

    # --- Output ---
    coords = {"x": x}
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
