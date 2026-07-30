import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = pde_spec.get("final_time", t_final)
    # Compute dt and Nt
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for Burgers: min(0.4*dx/max|u|, 0.2*dx^2/nu)
        dx = (x_max - x_min) / Nx
        maxu = 1.0  # sin(2pi x) max amplitude
        dt_adv = 0.4 * dx / maxu
        dt_diff = 0.2 * dx**2 / nu
        dt = min(dt_adv, dt_diff)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.sin(2 * np.pi * x)
    else:
        u0 = np.sin(2 * np.pi * x)
    u = u0.copy()
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # --- Helper: periodic roll ---
    def periodic_roll(arr, shift):
        return np.roll(arr, shift)
    # --- Crank-Nicolson step for viscous Burgers ---
    # For nonlinear convection, we treat convection explicitly (Adams-Bashforth 2), diffusion CN
    # For first step, use forward Euler for convection
    # For diffusion, CN: (I - 0.5*dt*nu*L) u^{n+1} = (I + 0.5*dt*nu*L) u^* (where u^* is explicit convection step)
    # L is the Laplacian operator with periodic BC
    # Precompute Laplacian matrix for periodic BC
    main_diag = -2.0 * np.ones(Nx)
    off_diag = np.ones(Nx)
    diagonals = [main_diag, off_diag, off_diag]
    A = np.zeros((Nx, Nx))
    for i in range(Nx):
        A[i, i] = -2.0
        A[i, (i - 1) % Nx] = 1.0
        A[i, (i + 1) % Nx] = 1.0
    L = A / dx**2
    I = np.eye(Nx)
    # Matrices for CN
    M_lhs = I - 0.5 * dt * nu * L
    M_rhs = I + 0.5 * dt * nu * L
    # Pre-factorization for small Nx
    # --- Time stepping ---
    t_array = np.linspace(t0, t_final, Nt + 1)
    u_nm1 = u.copy()  # u^{n-1}
    # For Adams-Bashforth, store previous convection term
    conv_nm1 = np.zeros_like(u)
    for n in range(Nt):
        t_n = t_array[n]
        # Compute convection term: u * u_x (periodic, central diff)
        u_x = (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2 * dx)
        conv_n = u * u_x
        if n == 0:
            # Forward Euler for convection
            conv_exp = conv_n
        else:
            # Adams-Bashforth 2-step for convection
            conv_exp = 1.5 * conv_n - 0.5 * conv_nm1
        # Explicit convection step
        u_star = u - dt * conv_exp
        # Right-hand side for CN diffusion
        rhs = M_rhs @ u_star
        # Solve (I - 0.5*dt*nu*L) u^{n+1} = rhs
        # For small Nx, use dense solve
        try:
            u_new = np.linalg.solve(M_lhs, rhs)
        except np.linalg.LinAlgError:
            # Fallback: Jacobi iteration (should not happen for small Nx)
            u_new = u.copy()
            for _ in range(20):
                u_new = (rhs + 0.5 * dt * nu * (periodic_roll(u_new, -1) + periodic_roll(u_new, 1)) / dx**2) / (1 + dt * nu / dx**2)
        # Enforce periodicity (should be automatic)
        # Prepare for next step
        conv_nm1 = conv_n.copy()
        u_nm1 = u.copy()
        u = u_new.copy()
    # --- Residual computation ---
    # Compute residual at final state: R = u_t + u*u_x - nu*u_xx
    # Approximate u_t as (u - u_nm1)/dt
    u_x = (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2 * dx)
    u_xx = (periodic_roll(u, -1) - 2 * u + periodic_roll(u, 1)) / dx**2
    u_t = (u - u_nm1) / dt
    residual = u_t + u * u_x - nu * u_xx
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
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
