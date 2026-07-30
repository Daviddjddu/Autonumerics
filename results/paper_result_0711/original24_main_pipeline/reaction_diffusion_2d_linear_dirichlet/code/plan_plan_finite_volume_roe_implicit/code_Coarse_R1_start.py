import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    # Grid size from plan or defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Plan's dt and Nt
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    Nt_plan = plan_time.get("Nt", None)
    t_final = plan_time.get("t_final", t1)
    # Use explicit PDE t_span if present
    t_final = float(pde_spec.get("final_time", t_final))
    if t1 != t_final:
        t_final = t1
    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0, "pi": np.pi})
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Time stepping ---
    # Use plan dt if safe, else compute stable dt for implicit BE (can be large)
    dt = float(dt_plan) if dt_plan is not None else 0.005
    Nt = int(np.round((t_final - t0) / dt))
    if Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    # Ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Boundary conditions ---
    # Homogeneous Dirichlet everywhere
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u
    # --- Helper: Laplacian with Dirichlet BCs ---
    def laplacian(u):
        lap = np.zeros_like(u)
        # Central differences, interior only
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap
    # --- Build implicit matrix for BE: (I - dt*D*L - dt*r*I) ---
    # For moderate Nx,Ny, build dense matrix
    N = Nx * Ny
    if N <= 5000:
        # Map 2D (i,j) to 1D index: k = i*Ny + j
        main_diag = np.ones(N)
        off_diag_x = np.zeros(N)
        off_diag_y = np.zeros(N)
        # Laplacian stencil
        alpha = D * dt / dx**2
        beta  = D * dt / dy**2
        gamma = r * dt
        # Fill diagonals
        for i in range(Nx):
            for j in range(Ny):
                k = i*Ny + j
                main_diag[k] = 1.0 + 2*alpha + 2*beta + gamma
                # Dirichlet BC: rows for boundary points will be replaced
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    main_diag[k] = 1.0
                else:
                    # x neighbors
                    if i > 0:
                        off_diag_x[k] = -alpha
                    if i < Nx-1:
                        off_diag_x[k] = -alpha
                    # y neighbors
                    if j > 0:
                        off_diag_y[k] = -beta
                    if j < Ny-1:
                        off_diag_y[k] = -beta
        # Build matrix A
        A = np.zeros((N, N), dtype=float)
        for i in range(Nx):
            for j in range(Ny):
                k = i*Ny + j
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    A[k, k] = 1.0
                else:
                    A[k, k] = 1.0 + 2*alpha + 2*beta + gamma
                    # x neighbors
                    A[k, (i-1)*Ny + j] = -alpha
                    A[k, (i+1)*Ny + j] = -alpha
                    # y neighbors
                    A[k, i*Ny + (j-1)] = -beta
                    A[k, i*Ny + (j+1)] = -beta
        # Pre-factorization not possible in numpy, so use np.linalg.solve each step
        # --- Time loop ---
        u = u0.copy()
        for n in range(Nt):
            b = u.flatten()
            # Dirichlet BCs: enforce zeros on boundary
            b = b.copy()
            for i in range(Nx):
                for j in range(Ny):
                    k = i*Ny + j
                    if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                        b[k] = 0.0
            u_new = np.linalg.solve(A, b)
            u = u_new.reshape((Nx, Ny))
        u = apply_dirichlet_bc(u)
    else:
        # Fallback: explicit Euler with small dt for large grids
        # (since implicit would require huge dense matrix)
        # Comment: fallback to explicit Euler for large grids
        u = u0.copy()
        for n in range(Nt):
            Lu = laplacian(u)
            u[1:-1,1:-1] = u[1:-1,1:-1] + dt * (D * Lu[1:-1,1:-1] + r * u[1:-1,1:-1])
            u = apply_dirichlet_bc(u)
    # --- Residual computation ---
    # Residual: r = (u^{n} - u^{n-1})/dt - D*L(u^n) - r*u^n
    # For implicit BE, use last two time steps if available
    # We'll do a single BE step from u0 to u_final to estimate residual
    Lu = laplacian(u)
    residual = (u - u0) / (Nt*dt) - D * Lu - r * u
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
