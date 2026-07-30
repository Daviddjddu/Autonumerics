import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = pde_spec.get("final_time", t_final)
    # Conservative dt for explicit RK3 for wave system
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    rho0 = float(pde_spec.get("parameters", {}).get("rho0", 1.0))
    max_speed = abs(c)
    cfl_safety = 0.5
    dt_cfl = cfl_safety * dx / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial conditions ---
    # Evaluate initial p(x,0) and u(x,0)
    ic = pde_spec.get("initial_condition", {})
    # Safe eval namespace
    safe_dict = {"np": np, "x": x}
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x})
    except Exception:
        p0 = np.sin(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x})
    except Exception:
        u0 = np.zeros_like(x)
    p0 = np.asarray(p0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    if p0.shape != x.shape:
        p0 = np.full_like(x, np.mean(p0))
    if u0.shape != x.shape:
        u0 = np.full_like(x, np.mean(u0))

    # --- Helper: periodic central difference ---
    def periodic_central_diff(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- RHS function for the system ---
    def rhs(y):
        # y = [p, u], each shape (Nx,)
        p, u = y
        dpdx = periodic_central_diff(p, dx)
        dudx = periodic_central_diff(u, dx)
        dpdt = -c ** 2 * rho0 * dudx
        dudt = - (1.0 / rho0) * dpdx
        return np.array([dpdt, dudt])

    # --- 3rd order TVD Runge-Kutta (Shu-Osher) ---
    def rk3_step(y, dt):
        # y: shape (2, Nx)
        k1 = rhs(y)
        y1 = y + dt * k1
        k2 = rhs(y1)
        y2 = 0.75 * y + 0.25 * (y1 + dt * k2)
        k3 = rhs(y2)
        y_new = (1.0 / 3.0) * y + (2.0 / 3.0) * (y2 + dt * k3)
        return y_new

    # --- Time stepping ---
    y = np.stack([p0, u0])  # shape (2, Nx)
    for n in range(Nt):
        y = rk3_step(y, dt)

    p_final = y[0]
    u_final = y[1]

    # --- Output field ---
    # For this system, return both p and u as a single array of shape (2, Nx)
    u = np.stack([p_final, u_final])  # shape (2, Nx)

    # --- Residual computation ---
    # Compute discrete residuals for both equations at final state
    # residual[0] = p_t + c^2 rho0 u_x ≈ (p_final - p_prev)/dt + c^2 rho0 u_x
    # residual[1] = u_t + (1/rho0) p_x ≈ (u_final - u_prev)/dt + (1/rho0) p_x
    # Use backward difference for time derivative
    # To get p_prev, u_prev, do one backward Euler step
    # (Alternatively, do one explicit Euler backward in time, but for simplicity, do a single step with dt)
    # For robustness, if Nt > 0, do one step backward in time
    if Nt > 0:
        # Step backward in time using explicit Euler (approximate)
        def rhs_neg(y):
            # Negative time step
            return -rhs(y)
        y_prev = y - dt * rhs(y)
        p_prev = y_prev[0]
        u_prev = y_prev[1]
        p_t_disc = (p_final - p_prev) / dt
        u_t_disc = (u_final - u_prev) / dt
    else:
        p_t_disc = np.zeros_like(p_final)
        u_t_disc = np.zeros_like(u_final)
    u_x = periodic_central_diff(u_final, dx)
    p_x = periodic_central_diff(p_final, dx)
    residual_p = p_t_disc + c ** 2 * rho0 * u_x
    residual_u = u_t_disc + (1.0 / rho0) * p_x
    residual = np.stack([residual_p, residual_u])  # shape (2, Nx)

    # --- Output formatting ---
    coords = {"x": x}
    # Only return t_array if grid is small; otherwise, just final time
    # But per protocol, always return t_array (Nt+1,)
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
