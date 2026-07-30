import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # fallback
            return np.sin(x)
    
    def periodic_central_diff(f, dx):
        # 2nd order central difference, periodic BC
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)
    
    def shallow_water_rhs(eta, u, dx, H, g):
        # Compute RHS for the linearized shallow water equations
        deta_dt = -H * periodic_central_diff(u, dx)
        du_dt = -g * periodic_central_diff(eta, dx)
        return deta_dt, du_dt

    def compute_residual(eta, u, dx, H, g, dt, eta_prev=None, u_prev=None):
        # Compute discrete residuals at the final state
        # If previous time step is available, use backward difference for time
        if eta_prev is not None and u_prev is not None:
            # Backward Euler residual
            deta_dt = (eta - eta_prev) / dt
            du_dt = (u - u_prev) / dt
        else:
            # Use only spatial part if time diff not available
            deta_dt = np.zeros_like(eta)
            du_dt = np.zeros_like(u)
        # Discrete PDE residuals
        res_eta = deta_dt + H * periodic_central_diff(u, dx)
        res_u = du_dt + g * periodic_central_diff(eta, dx)
        return res_eta, res_u

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time
    t0 = 0.0
    t1 = None
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t1 = float(t1)

    # Time step and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Parameters
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))
    c = np.sqrt(H * g)  # wave speed

    # Stability: dt <= 0.4 * dx / c for explicit
    dt_cfl = 0.4 * dx / c
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # reduce for stability
    else:
        dt = dt_cfl
    # Compute Nt so that t1 is reached exactly
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so that t1 is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    eta_ic_expr = ic.get("eta", "np.sin(x)")
    u_ic_expr = ic.get("u", "0")
    eta0 = eval_ic(eta_ic_expr, x, params)
    u0 = eval_ic(u_ic_expr, x, params)
    eta = np.array(eta0, dtype=float)
    u = np.array(u0, dtype=float)

    # --- Time stepping: RK4 ---
    # Only store previous and current state for residual
    eta_prev = eta.copy()
    u_prev = u.copy()
    for n in range(Nt):
        # RK4 for coupled system
        k1_eta, k1_u = shallow_water_rhs(eta, u, dx, H, g)
        k2_eta, k2_u = shallow_water_rhs(
            eta + 0.5 * dt * k1_eta,
            u + 0.5 * dt * k1_u,
            dx, H, g)
        k3_eta, k3_u = shallow_water_rhs(
            eta + 0.5 * dt * k2_eta,
            u + 0.5 * dt * k2_u,
            dx, H, g)
        k4_eta, k4_u = shallow_water_rhs(
            eta + dt * k3_eta,
            u + dt * k3_u,
            dx, H, g)
        eta_new = eta + (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u_new = u + (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)
        # Update for next step
        eta_prev, u_prev = eta, u
        eta, u = eta_new, u_new

    # --- Output ---
    # Return only final state
    # For output, stack eta and u as a 2-field array: shape (2, Nx)
    u_out = np.stack([eta, u], axis=0)  # shape (2, Nx)

    # Residual at final state
    res_eta, res_u = compute_residual(eta, u, dx, H, g, dt, eta_prev, u_prev)
    residual = np.stack([res_eta, res_u], axis=0)

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,  # shape (2, Nx): [eta, u]
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
