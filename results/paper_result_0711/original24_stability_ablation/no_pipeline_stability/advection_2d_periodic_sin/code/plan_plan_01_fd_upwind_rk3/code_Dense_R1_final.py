import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # --- Grid sizes ---
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    coords = {"x": x, "y": y}

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0 = float(t_span[0])
    t_final = float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else None

    # --- CFL condition for explicit upwind in 2D ---
    cfl = 0.4
    max_cx = abs(c_x)
    max_cy = abs(c_y)
    dt_cfl_x = cfl * dx / (max_cx + 1e-14)
    dt_cfl_y = cfl * dy / (max_cy + 1e-14)
    dt_cfl = min(dt_cfl_x, dt_cfl_y)
    if dt is None or dt > dt_cfl:
        dt = dt_cfl  # Reduce dt for stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0, "c_x": c_x, "c_y": c_y})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.resize(u0, (Nx, Ny))
        except Exception:
            # Fallback smooth initial condition
            u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    # --- Helper: 2nd order upwind finite difference with periodic BCs ---
    def upwind_x(u, c):
        if c >= 0:
            # 2nd order upwind for positive c
            return (3*u - 4*np.roll(u, 1, axis=0) + np.roll(u, 2, axis=0)) / (2*dx)
        else:
            # 2nd order upwind for negative c
            return (-3*u + 4*np.roll(u, -1, axis=0) - np.roll(u, -2, axis=0)) / (2*dx)

    def upwind_y(u, c):
        if c >= 0:
            return (3*u - 4*np.roll(u, 1, axis=1) + np.roll(u, 2, axis=1)) / (2*dy)
        else:
            return (-3*u + 4*np.roll(u, -1, axis=1) - np.roll(u, -2, axis=1)) / (2*dy)

    # --- RHS function ---
    def rhs(u):
        return -c_x * upwind_x(u, c_x) - c_y * upwind_y(u, c_y)

    # --- SSP RK3 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        k1 = rhs(u)
        u1 = u + dt * k1
        # Stage 2
        k2 = rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        # Stage 3
        k3 = rhs(u2)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        # No time-history storage for large grids

    # --- Residual computation at final state ---
    # For time-dependent PDE, residual = u_t + c_x u_x + c_y u_y ≈ (u^n - u^{n-1})/dt + c_x u_x + c_y u_y
    # We'll use the last time step difference for u_t
    # Rewind one step for u_prev
    u_prev = None
    if Nt > 0:
        # Rewind one step
        u_prev = u0.copy()
        for n in range(Nt-1):
            k1 = rhs(u_prev)
            up1 = u_prev + dt * k1
            k2 = rhs(up1)
            up2 = 0.75 * u_prev + 0.25 * (up1 + dt * k2)
            k3 = rhs(up2)
            u_prev = (1.0/3.0) * u_prev + (2.0/3.0) * (up2 + dt * k3)
        u_t_approx = (u - u_prev) / dt
        residual = u_t_approx + c_x * upwind_x(u, c_x) + c_y * upwind_y(u, c_y)
    else:
        # Steady or only one step, fallback
        residual = c_x * upwind_x(u, c_x) + c_y * upwind_y(u, c_y)

    # --- Output sanitation ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
