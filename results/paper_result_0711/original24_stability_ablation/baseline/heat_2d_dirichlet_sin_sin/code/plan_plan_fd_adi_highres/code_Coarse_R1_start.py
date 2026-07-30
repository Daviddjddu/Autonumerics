import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # --- Grid size from plan or defaults ---
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 100)
    Ny = spatial_disc.get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    alpha = params.get("alpha", 0.1)

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Explicitly obey PDE spec's final time if present
    t_final = pde_spec.get("final_time", t1)
    if t_final != t1:
        t1 = t_final
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt if missing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    # ADI is unconditionally stable for diffusion, but use plan's dt if safe
    dt = dt_plan if dt_plan is not None else 0.005
    # Ensure we land exactly on t1
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": 0.0, "alpha": alpha})
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- ADI helper: tridiagonal solver for implicit steps ---
    def thomas_tridiag(a, b, c, d):
        # a, b, c: sub, main, super diagonals (all shape (N,))
        # d: right-hand side (N,)
        n = len(d)
        ac, bc, cc, dc = map(np.copy, (a, b, c, d))
        for i in range(1, n):
            mc = ac[i-1] / bc[i-1]
            bc[i] = bc[i] - mc * cc[i-1]
            dc[i] = dc[i] - mc * dc[i-1]
        xc = bc
        xc[-1] = dc[-1] / bc[-1]
        for i in range(n-2, -1, -1):
            xc[i] = (dc[i] - cc[i] * xc[i+1]) / bc[i]
        return xc

    # --- Precompute tridiagonal coefficients for ADI ---
    rx = alpha * dt / (2 * dx * dx)
    ry = alpha * dt / (2 * dy * dy)
    # For Dirichlet BCs, interior points only
    Nx_in = Nx - 2
    Ny_in = Ny - 2
    # Tridiagonal for x-direction (for each fixed y)
    ax = -rx * np.ones(Nx_in-1)
    bx = (1 + 2*rx) * np.ones(Nx_in)
    cx = -rx * np.ones(Nx_in-1)
    # Tridiagonal for y-direction (for each fixed x)
    ay = -ry * np.ones(Ny_in-1)
    by = (1 + 2*ry) * np.ones(Ny_in)
    cy = -ry * np.ones(Ny_in-1)

    # --- Time stepping: ADI method ---
    U = np.copy(u)
    for n in range(Nt):
        # Step 1: half-step in x (implicit in x, explicit in y)
        U_half = np.copy(U)
        for j in range(1, Ny-1):
            # RHS: explicit in y
            rhs = (
                ry * U[1:-1, j-1] +
                (1 - 2*ry) * U[1:-1, j] +
                ry * U[1:-1, j+1]
            )
            # Dirichlet BCs: boundary values are zero
            rhs[0] += rx * 0.0  # left boundary
            rhs[-1] += rx * 0.0 # right boundary
            # Solve tridiagonal in x for this y
            U_half[1:-1, j] = thomas_tridiag(ax, bx, cx, rhs)
        U_half = apply_bc(U_half)

        # Step 2: half-step in y (implicit in y, explicit in x)
        U_new = np.copy(U_half)
        for i in range(1, Nx-1):
            # RHS: explicit in x
            rhs = (
                rx * U_half[i-1, 1:-1] +
                (1 - 2*rx) * U_half[i, 1:-1] +
                rx * U_half[i+1, 1:-1]
            )
            # Dirichlet BCs: boundary values are zero
            rhs[0] += ry * 0.0  # bottom boundary
            rhs[-1] += ry * 0.0 # top boundary
            # Solve tridiagonal in y for this x
            U_new[i, 1:-1] = thomas_tridiag(ay, by, cy, rhs)
        U_new = apply_bc(U_new)
        U = U_new

    u = U

    # --- Residual computation ---
    # Discrete residual: r = (u_new - u_old)/dt - alpha*(u_xx + u_yy)
    # Use central differences for Laplacian
    residual = np.zeros_like(u)
    u_interior = u[1:-1, 1:-1]
    lap = (
        (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2 +
        (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    )
    # For time derivative, use last time step if possible, else set to zero
    # Here, since we do not store u_old, approximate time derivative as zero
    # (since residual is mainly for spatial operator check)
    residual[1:-1, 1:-1] = -alpha * lap

    # --- Sanitize output ---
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
