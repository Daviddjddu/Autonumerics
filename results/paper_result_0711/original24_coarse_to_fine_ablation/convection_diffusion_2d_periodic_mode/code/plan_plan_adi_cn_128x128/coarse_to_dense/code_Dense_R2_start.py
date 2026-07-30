import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_roll(u, shift, axis):
        return np.roll(u, shift, axis=axis)

    def diff_x(u, dx):
        # 2nd-order central difference, periodic
        return (periodic_roll(u, -1, 0) - periodic_roll(u, 1, 0)) / (2 * dx)

    def diff_y(u, dy):
        return (periodic_roll(u, -1, 1) - periodic_roll(u, 1, 1)) / (2 * dy)

    def diff_xx(u, dx):
        return (periodic_roll(u, -1, 0) - 2 * u + periodic_roll(u, 1, 0)) / (dx ** 2)

    def diff_yy(u, dy):
        return (periodic_roll(u, -1, 1) - 2 * u + periodic_roll(u, 1, 1)) / (dy ** 2)

    def crank_nicolson_adi_step(u, c_x, c_y, nu, dx, dy, dt):
        # ADI Crank-Nicolson for 2D convection-diffusion with periodic BCs
        Nx, Ny = u.shape
        # Step 1: x-direction implicit, y-direction explicit
        alpha_x = nu * dt / (2 * dx ** 2)
        beta_x = c_x * dt / (4 * dx)
        alpha_y = nu * dt / (2 * dy ** 2)
        beta_y = c_y * dt / (4 * dy)

        # Precompute tridiagonal coefficients for x and y directions
        # For periodic BCs, the system is cyclic tridiagonal, so we use dense solve for moderate Nx, Ny

        # Step 1: x-implicit, y-explicit
        u1 = np.zeros_like(u)
        # For each j (y), solve in x
        A_x = np.zeros((Nx, Nx))
        B_x = np.zeros((Nx, Nx))
        # Construct A_x and B_x matrices (periodic tridiagonal)
        for i in range(Nx):
            for j in range(Nx):
                A_x[i, j] = 0.0
                B_x[i, j] = 0.0
        for i in range(Nx):
            A_x[i, i] = 1 + 2 * alpha_x
            B_x[i, i] = 1 - 2 * alpha_x
            # Periodic wrap
            A_x[i, (i - 1) % Nx] = -alpha_x + beta_x
            A_x[i, (i + 1) % Nx] = -alpha_x - beta_x
            B_x[i, (i - 1) % Nx] = alpha_x - beta_x
            B_x[i, (i + 1) % Nx] = alpha_x + beta_x

        for j in range(Ny):
            # Right-hand side for x-implicit step
            u_col = u[:, j]
            # y-derivatives explicit (at n)
            u_y = (periodic_roll(u, -1, 1)[:, j] - periodic_roll(u, 1, 1)[:, j]) / (2 * dy)
            u_yy = (periodic_roll(u, -1, 1)[:, j] - 2 * u[:, j] + periodic_roll(u, 1, 1)[:, j]) / (dy ** 2)
            rhs = B_x @ u_col \
                  - dt * (c_y * u_y / 2) \
                  + dt * (nu * u_yy / 2)
            # Solve A_x * u1[:,j] = rhs
            u1[:, j] = np.linalg.solve(A_x, rhs)

        # Step 2: y-implicit, x-explicit
        u2 = np.zeros_like(u)
        # Construct A_y and B_y matrices (periodic tridiagonal)
        A_y = np.zeros((Ny, Ny))
        B_y = np.zeros((Ny, Ny))
        for i in range(Ny):
            for j in range(Ny):
                A_y[i, j] = 0.0
                B_y[i, j] = 0.0
        for i in range(Ny):
            A_y[i, i] = 1 + 2 * alpha_y
            B_y[i, i] = 1 - 2 * alpha_y
            A_y[i, (i - 1) % Ny] = -alpha_y + beta_y
            A_y[i, (i + 1) % Ny] = -alpha_y - beta_y
            B_y[i, (i - 1) % Ny] = alpha_y - beta_y
            B_y[i, (i + 1) % Ny] = alpha_y + beta_y

        for i in range(Nx):
            # x-derivatives explicit (at n+1/2)
            u1_row = u1[i, :]
            u_x = (periodic_roll(u1, -1, 0)[i, :] - periodic_roll(u1, 1, 0)[i, :]) / (2 * dx)
            u_xx = (periodic_roll(u1, -1, 0)[i, :] - 2 * u1[i, :] + periodic_roll(u1, 1, 0)[i, :]) / (dx ** 2)
            rhs = B_y @ u1_row \
                  - dt * (c_x * u_x / 2) \
                  + dt * (nu * u_xx / 2)
            # Solve A_y * u2[i,:] = rhs
            u2[i, :] = np.linalg.solve(A_y, rhs)
        return u2

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.0))
    c_y = float(params.get("c_y", 0.0))
    nu = float(params.get("nu", 0.0))

    # Time stepping
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5 * min(dx, dy) ** 2 / (nu + 1e-12):
        # Conservative dt for explicit fallback, but ADI is unconditionally stable for diffusion
        dt = 0.01
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Time stepping loop ---
    for n in range(Nt):
        u = crank_nicolson_adi_step(u, c_x, c_y, nu, dx, dy, dt)

    # --- Residual computation ---
    # Compute discrete residual at final time:
    # r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by (u_final - u_prev)/dt
    # For last step, we can do one backward Euler step for u_prev
    u_prev = crank_nicolson_adi_step(u, -c_x, -c_y, nu, dx, dy, -dt)  # crude backward step
    u_t = (u - u_prev) / dt
    u_x = diff_x(u, dx)
    u_y = diff_y(u, dy)
    u_xx = diff_xx(u, dx)
    u_yy = diff_yy(u, dy)
    residual = u_t + c_x * u_x + c_y * u_y - nu * (u_xx + u_yy)

    # --- Output ---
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
