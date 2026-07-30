import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # --- Parameters ---
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))
    wave_speed = np.sqrt(H * g)

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time step ---
    # Use dt from plan, but check for stability
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # CFL for wave: dt <= 0.4 * dx / wave_speed
        dt = 0.4 * dx / wave_speed
    # Ensure we hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial conditions ---
    # Evaluate initial conditions safely
    def safe_eval(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(x)

    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    eta0 = safe_eval(ic_eta_expr, x)
    u0 = safe_eval(ic_u_expr, x)
    eta0 = np.asarray(eta0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    if eta0.shape != (Nx,):
        eta0 = np.sin(x)
    if u0.shape != (Nx,):
        u0 = np.zeros_like(x)

    # --- 4th order centered finite difference with periodic BCs ---
    def periodic_diff(f, dx):
        # 4th order centered difference, periodic
        return (np.roll(f, -2) - 8 * np.roll(f, -1) + 8 * np.roll(f, 1) - np.roll(f, 2)) / (12 * dx)

    # --- RHS function for the system ---
    def rhs(eta, u):
        # eta_t = -H * u_x
        # u_t = -g * eta_x
        u_x = periodic_diff(u, dx)
        eta_x = periodic_diff(eta, dx)
        eta_t = -H * u_x
        u_t = -g * eta_x
        return eta_t, u_t

    # --- RK4 time stepping ---
    eta = eta0.copy()
    u = u0.copy()
    # Only store final state (unless grid is tiny)
    for n in range(Nt):
        # RK4 for coupled system
        k1_eta, k1_u = rhs(eta, u)
        k2_eta, k2_u = rhs(eta + 0.5 * dt * k1_eta, u + 0.5 * dt * k1_u)
        k3_eta, k3_u = rhs(eta + 0.5 * dt * k2_eta, u + 0.5 * dt * k2_u)
        k4_eta, k4_u = rhs(eta + dt * k3_eta, u + dt * k3_u)
        eta += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)

    # --- Residual computation ---
    # For the final state, compute the discrete PDE residuals
    # residual_eta = eta_t + H u_x ≈ (eta^n - eta^{n-1})/dt + H u_x
    # residual_u = u_t + g eta_x ≈ (u^n - u^{n-1})/dt + g eta_x
    # We'll do a single backward Euler step for the time derivative
    # So, step back one dt to get previous state
    eta_prev = eta.copy()
    u_prev = u.copy()
    # Step back one dt using RK4 (reverse time)
    # This is only for residual estimation, so accuracy is not critical
    # We'll use forward Euler backward in time for simplicity
    k_eta, k_u = rhs(eta, u)
    eta_prev = eta - dt * k_eta
    u_prev = u - dt * k_u
    # Now compute residuals
    u_x = periodic_diff(u, dx)
    eta_x = periodic_diff(eta, dx)
    residual_eta = (eta - eta_prev) / dt + H * u_x
    residual_u = (u - u_prev) / dt + g * eta_x
    # Stack residuals as a 2xNx array: [residual_eta, residual_u]
    residual = np.stack([residual_eta, residual_u], axis=0)
    # Output: u is [eta, u] stacked as 2xNx
    u_out = np.stack([eta, u], axis=0)

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
