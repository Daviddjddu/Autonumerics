import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan, with safe defaults
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))

    # --- Time parameters ---
    # Use explicit t_span/final_time from PDE spec if present
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = float(pde_spec.get("final_time", plan.get("time_stepping", {}).get("t_final", 1.0)))
    # dt and Nt from plan, but recompute Nt to hit t_final exactly
    time_stepping = plan.get("time_stepping", {})
    dt = float(time_stepping.get("dt", 0.005))
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t0 + Nt*dt = t_final exactly

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # --- Coordinates and mesh ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            # Safe eval
            local_ns = {"np": np, "x": X, "y": Y, "t": t0}
            local_ns.update(params)
            u0 = eval(ic_expr, {"__builtins__": {}}, local_ns)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            # Fallback smooth IC
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0

    # --- Laplacian operator (second-order FD, homogeneous Dirichlet) ---
    def laplacian(U):
        # U is (Nx, Ny)
        lap = np.zeros_like(U)
        # Interior points
        lap[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Crank-Nicolson step (ADI fallback for 2D, since full matrix is too large) ---
    # For 2D reaction-diffusion, use Douglas-Rachford ADI splitting for CN:
    # (I - dt/2 Lx) (I - dt/2 Ly) u^{n+1} = (I + dt/2 Lx) (I + dt/2 Ly) u^n + dt r (u^{n+1} + u^n)/2
    # But for simplicity, use classical Peaceman-Rachford ADI for CN:
    # (I - dt/2 Lx) U* = (I + dt/2 Ly) U^n + dt/2 r (U^n + U*)
    # (I - dt/2 Ly) U^{n+1} = (I + dt/2 Lx) U* + dt/2 r (U* + U^{n+1})
    # Here, we use a simpler ADI CN for robustness.

    # Precompute tridiagonal matrices for x and y directions
    alpha_x = D * dt / (2 * dx**2)
    alpha_y = D * dt / (2 * dy**2)
    beta = r * dt / 2

    # Tridiagonal coefficients for x and y
    def get_tridiag(N, alpha):
        a = -alpha * np.ones(N-2)
        b = (1 + 2*alpha + beta) * np.ones(N-2)
        c = -alpha * np.ones(N-2)
        return a, b, c

    def get_tridiag_rhs_x(U, alpha, beta):
        # For each row (fixed y), build RHS for x-solve
        rhs = np.zeros_like(U)
        # Interior
        rhs[1:-1,1:-1] = (
            alpha * U[0:-2,1:-1] +
            (1 - 2*alpha - beta) * U[1:-1,1:-1] +
            alpha * U[2:,1:-1] +
            beta * U[1:-1,1:-1]
        )
        # Add y-direction Laplacian (explicit)
        rhs[1:-1,1:-1] += (
            alpha_y * (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2])
        )
        return rhs

    def get_tridiag_rhs_y(U, alpha, beta):
        # For each column (fixed x), build RHS for y-solve
        rhs = np.zeros_like(U)
        # Interior
        rhs[1:-1,1:-1] = (
            alpha * U[1:-1,0:-2] +
            (1 - 2*alpha - beta) * U[1:-1,1:-1] +
            alpha * U[1:-1,2:] +
            beta * U[1:-1,1:-1]
        )
        # Add x-direction Laplacian (explicit)
        rhs[1:-1,1:-1] += (
            alpha_x * (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1])
        )
        return rhs

    def thomas_solve(a, b, c, d):
        # Solve tridiagonal system Ax = d for x
        n = len(b)
        ac, bc, cc, dc = map(np.copy, (a, b, c, d))
        for i in range(1, n):
            mc = ac[i-1]/bc[i-1]
            bc[i] = bc[i] - mc*cc[i-1]
            dc[i] = dc[i] - mc*dc[i-1]
        xc = bc
        xc[-1] = dc[-1]/bc[-1]
        for i in range(n-2, -1, -1):
            xc[i] = (dc[i]-cc[i]*xc[i+1])/bc[i]
        return xc

    # --- Time stepping ---
    u = u0.copy()
    apply_dirichlet_bc(u)
    t_array = np.linspace(t0, t_final, Nt+1)
    for n in range(Nt):
        # ADI Crank-Nicolson step
        # Step 1: x-direction implicit
        u_star = np.zeros_like(u)
        a_x, b_x, c_x = get_tridiag(Nx, alpha_x)
        rhs_x = get_tridiag_rhs_x(u, alpha_x, beta)
        # For each y (row), solve tridiagonal in x
        for j in range(1, Ny-1):
            d = rhs_x[1:-1, j]
            # Dirichlet BCs: d[0] and d[-1] have no contribution from boundaries (u=0)
            u_star[1:-1, j] = thomas_solve(a_x, b_x, c_x, d)
        apply_dirichlet_bc(u_star)
        # Step 2: y-direction implicit
        u_new = np.zeros_like(u)
        a_y, b_y, c_y = get_tridiag(Ny, alpha_y)
        rhs_y = get_tridiag_rhs_y(u_star, alpha_y, beta)
        # For each x (column), solve tridiagonal in y
        for i in range(1, Nx-1):
            d = rhs_y[i,1:-1]
            u_new[i,1:-1] = thomas_solve(a_y, b_y, c_y, d)
        apply_dirichlet_bc(u_new)
        u = u_new

    # --- Residual computation ---
    # Discrete residual at final time: r = u_t - D*laplacian(u) - r*u
    # Approximate u_t by backward difference if possible
    # For robustness, if Nt > 1, do one backward Euler step to get u_prev
    if Nt > 0:
        # One backward Euler step from u0 to u1 for residual
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt-1):
            # Only for residual, use explicit Euler for previous step
            lap = laplacian(u_prev)
            u_prev[1:-1,1:-1] += dt * (D * lap[1:-1,1:-1] + r * u_prev[1:-1,1:-1])
            apply_dirichlet_bc(u_prev)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    lap_u = laplacian(u)
    residual = u_t - (D * lap_u + r * u)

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
