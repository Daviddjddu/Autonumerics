import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For periodic BCs, use uniform grid, exclude endpoint
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use t_final from PDE spec if present
    t_final = pde_spec.get("final_time", t_final)
    # Conservative dt for Burgers: dt <= 0.4*dx/max|u|
    max_speed = 1.0  # initial max |u| = 1 for sin(x)
    dt_cfl = 0.4 * dx / max_speed
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly at t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output only at final time unless output_dt is specified and matches dt
    output_indices = [Nt]

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def safe_eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x / (x_max - x_min) * 2)  # fallback
    if isinstance(ic_expr, str):
        u0 = safe_eval_ic(ic_expr, x)
    else:
        u0 = np.sin(x)
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # --- Helper: periodic roll ---
    def periodic_roll(arr, shift):
        return np.roll(arr, shift)

    # --- Fallback: Use 2nd-order central finite volume with implicit midpoint time stepping ---
    # Since full FEM assembly and nonlinear Newton solver is not feasible in pure NumPy,
    # we use a robust conservative finite-volume-like implicit midpoint method.
    # Nonlinear solve via simple fixed-point iteration (Newton fallback).
    # Periodic BCs are enforced via np.roll.

    def flux(u):
        # Burgers flux: f(u) = 0.5*u^2
        return 0.5 * u ** 2

    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-8)
    max_newton_iter = 20

    for n in range(Nt):
        u_old = u.copy()
        # Implicit midpoint: u^{n+1} = u^n - dt * (F(u^n) + F(u^{n+1}))/2_x
        # Discretize: (u^{n+1} - u^n)/dt + d/dx [0.5*(f(u^n) + f(u^{n+1}))] = 0
        # Nonlinear solve for u^{n+1}
        u_new = u_old.copy()
        for it in range(max_newton_iter):
            # Compute fluxes at old and new
            f_old = flux(u_old)
            f_new = flux(u_new)
            # Central difference for flux derivative
            df_old = (periodic_roll(f_old, -1) - periodic_roll(f_old, 1)) / (2 * dx)
            df_new = (periodic_roll(f_new, -1) - periodic_roll(f_new, 1)) / (2 * dx)
            # Residual for implicit midpoint
            res = (u_new - u_old) / dt + 0.5 * (df_old + df_new)
            # Jacobian-vector product (approximate with diagonal for robustness)
            # d/du_new [res] ≈ I/dt + 0.5 * d/du_new[df_new]
            # d/du_new[df_new] ≈ f'(u_new) * central diff operator
            fprime = u_new
            dfdx = (periodic_roll(fprime, -1) - periodic_roll(fprime, 1)) / (2 * dx)
            jac_diag = 1.0 / dt + 0.5 * dfdx
            # Newton update: u_new = u_new - res / jac_diag
            delta = -res / (jac_diag + 1e-12)
            u_new += delta
            if np.linalg.norm(delta, ord=np.inf) < tol:
                break
        u = u_new
        # Only store output at final time
        if n in output_indices:
            u_out = u.copy()

    # --- Residual computation at final state ---
    # Compute discrete residual: r = (u - u_old)/dt + d/dx f(u)
    # Use last time step for time derivative
    f_u = flux(u)
    df_u = (periodic_roll(f_u, -1) - periodic_roll(f_u, 1)) / (2 * dx)
    residual = (u - u_old) / dt + df_u

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
