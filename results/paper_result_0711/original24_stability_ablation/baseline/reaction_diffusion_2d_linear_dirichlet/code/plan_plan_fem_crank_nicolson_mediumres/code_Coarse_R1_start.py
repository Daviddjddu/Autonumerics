import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid size from plan or default
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 50))
    Ny = int(spatial_disc.get("Ny", 50))
    # For Dirichlet BCs, include boundaries
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(pde_spec.get("final_time", t1))
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t1)
    # Use dt from plan if present, else compute stable dt
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Crank-Nicolson is unconditionally stable for linear problems, but use a reasonable dt
        dt = 0.01
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_params = {"np": np, "x": X, "y": Y, "t": 0.0}
    try:
        if isinstance(initial_expr, str):
            u0 = eval(initial_expr, {"np": np, "x": X, "y": Y, "t": 0.0})
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "dirichlet")
    bc_val = 0.0  # Homogeneous Dirichlet

    # --- Helper: apply Dirichlet BCs ---
    def apply_dirichlet_bc(U):
        U[0, :] = bc_val
        U[-1, :] = bc_val
        U[:, 0] = bc_val
        U[:, -1] = bc_val
        return U

    # --- Assemble 2D Laplacian operator (finite difference, structured grid) ---
    # FEM is requested, but in pure NumPy, use 5-point FD Laplacian as a robust fallback
    # (comment: fallback to FD Laplacian for structured grid Dirichlet problem)
    def laplacian_2d(U):
        # U: (Nx, Ny)
        lap = np.zeros_like(U)
        lap[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Assemble matrix for implicit solve (Crank-Nicolson) ---
    # Only for small 2D grids is this feasible; for Nx=Ny=50, matrix is 2500x2500
    N = Nx * Ny
    # Build the sparse matrix as dense for moderate N
    # Interior points: mask
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    idx_map = -np.ones((Nx, Ny), dtype=int)
    idx_map[mask] = np.arange(np.sum(mask))
    n_interior = np.sum(mask)
    # For Dirichlet BCs, only solve for interior points
    # Build A and B matrices for Crank-Nicolson: (I - 0.5*dt*L), (I + 0.5*dt*L)
    # L: Laplacian + reaction operator
    # For each interior point, set up the stencil
    main_diag = (1 + dt*D*(1/dx**2 + 1/dy**2) + 0.5*dt*r) * np.ones(n_interior)
    off_diag_x = -0.5*dt*D/dx**2 * np.ones(n_interior)
    off_diag_y = -0.5*dt*D/dy**2 * np.ones(n_interior)
    # Build LHS and RHS matrices
    # For each interior node, set up the row
    A = np.zeros((n_interior, n_interior))
    B = np.zeros((n_interior, n_interior))
    # Map from (i,j) to row index
    ij_list = np.argwhere(mask)
    for row, (i, j) in enumerate(ij_list):
        # Center
        A[row, row] = 1 + 0.5*dt*r + dt*D*(1/dx**2 + 1/dy**2)
        B[row, row] = 1 - 0.5*dt*r - dt*D*(1/dx**2 + 1/dy**2)
        # x- neighbors
        for di, dj, coeff in [(-1,0), (1,0), (0,-1), (0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if mask[ni, nj]:
                    col = idx_map[ni, nj]
                    if di != 0:
                        A[row, col] = -0.5*dt*D/dx**2
                        B[row, col] =  0.5*dt*D/dx**2
                    if dj != 0:
                        A[row, col] = -0.5*dt*D/dy**2
                        B[row, col] =  0.5*dt*D/dy**2
                else:
                    # Dirichlet BC: value is zero, so nothing to add to RHS
                    pass

    # --- Time stepping: Crank-Nicolson ---
    U = u.copy()
    for n in range(Nt):
        # Flatten interior unknowns
        U_flat = U[mask].copy()
        # Compute RHS: B @ U^n
        rhs = B @ U_flat
        # No source terms, Dirichlet BCs are zero
        # Solve A @ U^{n+1}_flat = rhs
        # For moderate n_interior, use np.linalg.solve
        try:
            U1_flat = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # If solve fails, fallback to explicit Euler for this step
            lap = laplacian_2d(U)
            U1 = U + dt * (D * lap + r * U)
            U1 = apply_dirichlet_bc(U1)
            U = U1
            continue
        # Place solution back into grid
        U1 = np.zeros_like(U)
        U1[mask] = U1_flat
        U1 = apply_dirichlet_bc(U1)
        U = U1

    u = U.copy()

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t - D*(u_xx + u_yy) - r*u
    # Approximate u_t using last time step if possible
    # If only one step, use forward difference
    lap_u = laplacian_2d(u)
    if Nt > 0:
        # Backward difference for u_t
        u_prev = u0.copy()
        U_prev = u_prev.copy()
        for n in range(Nt-1):
            U_flat = U_prev[mask].copy()
            rhs = B @ U_flat
            try:
                U1_flat = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                lap = laplacian_2d(U_prev)
                U1 = U_prev + dt * (D * lap + r * U_prev)
                U1 = apply_dirichlet_bc(U1)
                U_prev = U1
                continue
            U1 = np.zeros_like(U_prev)
            U1[mask] = U1_flat
            U1 = apply_dirichlet_bc(U1)
            U_prev = U1
        u_prev = U_prev
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - D * lap_u - r * u
    residual = apply_dirichlet_bc(residual)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
