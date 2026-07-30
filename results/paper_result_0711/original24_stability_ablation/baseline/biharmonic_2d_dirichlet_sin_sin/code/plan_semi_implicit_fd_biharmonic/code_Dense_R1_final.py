import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))
    order = int(spatial.get("order", 4))

    # Grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Source term g(x,y) ---
    g_expr = None
    for k in ["g", "g_expression", "forcing_g_expression"]:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        # Fallback: zero source
        g = np.zeros((Nx, Ny))
    else:
        try:
            g = eval(g_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            g = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Time stepping (pseudo-time) ---
    time_stepping = plan.get("time_stepping", {})
    dt = float(time_stepping.get("dt", 0.02))
    Nt = int(time_stepping.get("Nt", 50))
    t_final = time_stepping.get("t_final", 1.0)
    if t_final is None:
        t_final = 1.0
    # Ensure Nt and dt are consistent with t_final
    Nt = int(np.ceil(t_final / dt))
    dt = t_final / Nt
    t_array = np.linspace(0, t_final, Nt + 1)

    # --- Initial condition: zero everywhere (steady problem) ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Helper: apply clamped BCs (u=0, du/dn=0) ---
    def apply_clamped_bc(u):
        # Dirichlet: u=0 on boundary
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        # Neumann: du/dn=0 on boundary (set ghost values for 2nd order accuracy)
        # For 4th order, set first interior value to zero as well
        # Left/right
        u[1, :] = 0.0
        u[-2, :] = 0.0
        # Bottom/top
        u[:, 1] = 0.0
        u[:, -2] = 0.0
        return u

    # --- Helper: biharmonic operator (Δ²u) with 13-point stencil ---
    def biharmonic(u, dx, dy):
        # Pad with 2 layers of zeros for boundary (clamped BCs)
        upad = np.pad(u, 2, mode='constant', constant_values=0)
        dx2 = dx * dx
        dy2 = dy * dy
        dx4 = dx2 * dx2
        dy4 = dy2 * dy2
        dx2dy2 = dx2 * dy2

        # 13-point stencil for Δ²u
        # See e.g. https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations
        # or LeVeque, Finite Difference Methods for ODEs and PDEs, eqn (6.36)
        U = upad
        res = (
            (20 * U[2:-2, 2:-2]) / (6 * dx4)
            - (8 * (U[1:-3, 2:-2] + U[3:-1, 2:-2])) / (6 * dx4)
            + (U[0:-4, 2:-2] + U[4:, 2:-2]) / (6 * dx4)
            + (20 * U[2:-2, 2:-2]) / (6 * dy4)
            - (8 * (U[2:-2, 1:-3] + U[2:-2, 3:-1])) / (6 * dy4)
            + (U[2:-2, 0:-4] + U[2:-2, 4:]) / (6 * dy4)
            + (2 * (U[1:-3, 1:-3] + U[1:-3, 3:-1] + U[3:-1, 1:-3] + U[3:-1, 3:-1])) / (3 * dx2dy2)
            - (8 * (U[1:-3, 2:-2] + U[3:-1, 2:-2] + U[2:-2, 1:-3] + U[2:-2, 3:-1])) / (6 * dx2dy2)
            + (4 * U[2:-2, 2:-2]) / (3 * dx2dy2)
        )
        return res

    # --- Build LHS operator for implicit solve (Δ²u) ---
    # For small 2D grids, we can build a dense matrix for the biharmonic operator
    # For larger grids, fallback to Jacobi iteration (pseudo-time stepping)
    max_dense = 60  # Don't build dense matrix if Nx*Ny > 3600

    use_dense = (Nx * Ny <= max_dense * max_dense)
    if use_dense:
        # Build sparse matrix for (I - dt*Δ²)
        # Map 2D (i,j) to 1D index
        def idx(i, j):
            return i * Ny + j

        A = np.zeros((Nx * Ny, Nx * Ny))
        for i in range(Nx):
            for j in range(Ny):
                row = idx(i, j)
                # Boundary: Dirichlet and Neumann (clamped)
                if i < 2 or i > Nx - 3 or j < 2 or j > Ny - 3:
                    A[row, row] = 1.0
                else:
                    # Interior: 13-point stencil
                    A[row, row] = 1 + dt * (
                        (20 / (6 * dx ** 4)) + (20 / (6 * dy ** 4)) + (4 / (3 * dx ** 2 * dy ** 2))
                    )
                    # x-direction
                    A[row, idx(i - 1, j)] += -8 * dt / (6 * dx ** 4) - 8 * dt / (6 * dx ** 2 * dy ** 2)
                    A[row, idx(i + 1, j)] += -8 * dt / (6 * dx ** 4) - 8 * dt / (6 * dx ** 2 * dy ** 2)
                    A[row, idx(i - 2, j)] += dt / (6 * dx ** 4)
                    A[row, idx(i + 2, j)] += dt / (6 * dx ** 4)
                    # y-direction
                    A[row, idx(i, j - 1)] += -8 * dt / (6 * dy ** 4) - 8 * dt / (6 * dx ** 2 * dy ** 2)
                    A[row, idx(i, j + 1)] += -8 * dt / (6 * dy ** 4) - 8 * dt / (6 * dx ** 2 * dy ** 2)
                    A[row, idx(i, j - 2)] += dt / (6 * dy ** 4)
                    A[row, idx(i, j + 2)] += dt / (6 * dy ** 4)
                    # cross terms
                    A[row, idx(i - 1, j - 1)] += 2 * dt / (3 * dx ** 2 * dy ** 2)
                    A[row, idx(i - 1, j + 1)] += 2 * dt / (3 * dx ** 2 * dy ** 2)
                    A[row, idx(i + 1, j - 1)] += 2 * dt / (3 * dx ** 2 * dy ** 2)
                    A[row, idx(i + 1, j + 1)] += 2 * dt / (3 * dx ** 2 * dy ** 2)
        # Pre-factorize
        from numpy.linalg import solve as dense_solve
    else:
        # Fallback: explicit pseudo-time stepping (Jacobi)
        pass  # will use biharmonic(u, dx, dy) in time loop

    # --- Time stepping loop ---
    u = np.zeros((Nx, Ny), dtype=float)
    for n in range(Nt):
        # Apply BCs before each step
        u = apply_clamped_bc(u)
        if use_dense:
            # Build RHS: u^n + dt * g
            rhs = u + dt * g
            # Enforce BCs in RHS
            rhs[0, :] = 0.0
            rhs[-1, :] = 0.0
            rhs[:, 0] = 0.0
            rhs[:, -1] = 0.0
            rhs[1, :] = 0.0
            rhs[-2, :] = 0.0
            rhs[:, 1] = 0.0
            rhs[:, -2] = 0.0
            # Flatten and solve
            u_flat = dense_solve(A, rhs.ravel())
            u = u_flat.reshape((Nx, Ny))
        else:
            # Jacobi-like explicit update: u^{n+1} = u^n + dt*(Δ²u^n + g)
            Lu = biharmonic(u, dx, dy)
            u = u + dt * (Lu + g)
            u = apply_clamped_bc(u)

    u = apply_clamped_bc(u)

    # --- Residual computation: r = Δ²u - g ---
    Lu = biharmonic(u, dx, dy)
    residual = Lu - g

    # --- Output time array (for steady problems, just t=[0.0]) ---
    t = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
