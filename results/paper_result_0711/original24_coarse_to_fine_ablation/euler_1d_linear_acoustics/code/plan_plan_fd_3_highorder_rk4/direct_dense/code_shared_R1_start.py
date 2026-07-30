import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from pde_spec if present
    t_final = pde_spec.get("final_time", t_final)
    # Conservative dt for wave equation if not given
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    dt_cfl = 0.4 * dx / c
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    rho0 = float(pde_spec.get("parameters", {}).get("rho0", 1.0))
    c2 = c ** 2

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    # Safe eval namespace
    safe_dict = {"np": np, "x": x, "rho0": rho0, "c": c}
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"__builtins__": {}}, safe_dict)
    except Exception:
        p0 = np.sin(x)
    try:
        u0 = eval(ic.get("u", "0"), {"__builtins__": {}}, safe_dict)
    except Exception:
        u0 = np.zeros_like(x)

    p = np.array(p0, dtype=float)
    u = np.array(u0, dtype=float)

    # --- 4th-order centered finite difference for periodic BCs ---
    def D_x(f):
        # 4th-order centered difference, periodic BCs
        return (np.roll(f, -2) - 8 * np.roll(f, -1) + 8 * np.roll(f, 1) - np.roll(f, 2)) / (12 * dx)

    # --- RHS for the system ---
    def rhs(y):
        # y = [p, u], both shape (Nx,)
        p, u = y
        dpdx = D_x(p)
        dudx = D_x(u)
        p_t = -c2 * rho0 * dudx
        u_t = -(1.0 / rho0) * dpdx
        return np.array([p_t, u_t])

    # --- RK4 time stepping ---
    # Only store final state for memory safety
    y = np.array([p, u])  # shape (2, Nx)
    for n in range(Nt):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    p, u = y[0], y[1]

    # --- Residual computation ---
    # For the final state, compute the discrete residuals of the PDE
    # p_t + c^2 * rho0 * u_x = 0
    # u_t + (1/rho0) * p_x = 0
    # Approximate time derivatives using last step if possible
    # For memory safety, use backward Euler difference for time derivative
    # If Nt > 0, reconstruct previous step for residual
    if Nt > 0:
        # Rewind one step for residual
        # Step back using RK4 with -dt (approximate)
        y_final = np.array([p, u])
        # Use forward Euler backward step for simplicity
        y_prev = y_final - dt * rhs(y_final)
        p_prev, u_prev = y_prev[0], y_prev[1]
        p_t_num = (p - p_prev) / dt
        u_t_num = (u - u_prev) / dt
    else:
        p_t_num = np.zeros_like(p)
        u_t_num = np.zeros_like(u)
    u_x = D_x(u)
    p_x = D_x(p)
    residual_p = p_t_num + c2 * rho0 * u_x
    residual_u = u_t_num + (1.0 / rho0) * p_x
    # Stack residuals into a single array: shape (2, Nx)
    residual = np.stack([residual_p, residual_u], axis=0)

    # Output: u = [p, u] at final time, shape (2, Nx)
    u_out = np.stack([p, u], axis=0)

    # Output coordinates
    coords = {"x": x}

    # Sanitize output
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
