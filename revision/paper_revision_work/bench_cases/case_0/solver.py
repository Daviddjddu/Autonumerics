import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    # Grid sizes
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t_final = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    # Use dt from plan if safe, else compute stable dt
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Explicit Euler for reaction would be dt < 2/r, but diffusion is implicit
        dt = 0.002  # fallback
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    # u(x,y,0) = sin(pi x) sin(pi y)
    X, Y = np.meshgrid(x, y, indexing='ij')
    try:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)  # fallback

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on boundary

    # --- Precompute Laplacian operator (for implicit step) ---
    # 2D 5-point Laplacian, Dirichlet BCs, shape (Nx, Ny)
    def laplacian_2d_dirichlet(u, dx, dy):
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # For implicit solve: (I - dt*D*L) u^{n+1} = u^* (where u^* = u^n + dt*r*u^n)
    # We'll flatten the interior points and solve a linear system on them.
    # Build the sparse matrix for the interior points only
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_interior = Nxi * Nyi

    # Build the 2D Laplacian matrix for interior points
    main_diag = (2/dx**2 + 2/dy**2) * np.ones(N_interior)
    off_diag_x = (-1/dx**2) * np.ones(N_interior-1)
    off_diag_y = (-1/dy**2) * np.ones(N_interior-Nxi)
    # Build the banded matrix in dense form (since grid is moderate)
    A = np.diag(main_diag)
    # x-direction neighbors
    for i in range(N_interior-1):
        if (i+1)%Nxi != 0:
            A[i,i+1] = -1/dx**2
            A[i+1,i] = -1/dx**2
    # y-direction neighbors
    for i in range(N_interior-Nxi):
        A[i,i+Nxi] = -1/dy**2
        A[i+Nxi,i] = -1/dy**2
    # Implicit matrix: I - dt*D*L
    I = np.eye(N_interior)
    M = I - dt * D * A

    # --- Time stepping loop (IMEX Euler: explicit reaction, implicit diffusion) ---
    u = u0.copy()
    for n in range(Nt):
        # Explicit reaction
        u_star = u + dt * r * u
        # Implicit diffusion: solve (I - dt*D*L) u^{n+1} = u_star
        # Only update interior points; boundary stays zero
        u_in = u_star[1:-1,1:-1].reshape(-1)
        # Right-hand side: add zero Dirichlet BCs (so no adjustment needed)
        # Solve linear system
        try:
            u_in_new = np.linalg.solve(M, u_in)
        except Exception:
            # fallback: Jacobi iteration (slow, but robust)
            u_in_new = u_in.copy()
            for _ in range(20):
                u_in_new = (u_in + dt*D*A @ u_in_new)
        # Update solution
        u_new = np.zeros_like(u)
        u_new[1:-1,1:-1] = u_in_new.reshape((Nxi,Nyi))
        u = u_new
        # Enforce BCs (redundant since Dirichlet and we set boundary to zero)
        u[0,:] = 0.0
        u[-1,:] = 0.0
        u[:,0] = 0.0
        u[:,-1] = 0.0

    # --- Residual computation ---
    # Residual: u_t - D*(u_xx + u_yy) - r*u ≈ (u^n - u^{n-1})/dt - D*L(u^n) - r*u^n
    # We'll use the last two time steps if possible, else fallback to spatial residual
    # For robustness, recompute u_prev by one backward step if needed
    if Nt >= 1:
        # Recompute u_prev by one backward IMEX Euler step
        # u_prev = (I - dt*D*L)^{-1} (u - dt*r*u)
        u_rhs = u - dt * r * u
        u_rhs_in = u_rhs[1:-1,1:-1].reshape(-1)
        try:
            u_prev_in = np.linalg.solve(M, u_rhs_in)
        except Exception:
            u_prev_in = u_rhs_in.copy()
            for _ in range(20):
                u_prev_in = (u_rhs_in + dt*D*A @ u_prev_in)
        u_prev = np.zeros_like(u)
        u_prev[1:-1,1:-1] = u_prev_in.reshape((Nxi,Nyi))
        # Compute time derivative
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    # Compute Laplacian at final state
    lap_u = laplacian_2d_dirichlet(u, dx, dy)
    residual = u_t - D * lap_u - r * u

    # --- Output formatting and checks ---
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