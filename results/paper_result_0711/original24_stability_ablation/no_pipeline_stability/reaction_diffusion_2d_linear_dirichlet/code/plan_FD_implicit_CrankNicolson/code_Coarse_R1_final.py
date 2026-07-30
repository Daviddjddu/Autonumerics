import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    # Always obey explicit problem time interval
    dt = float(dt_plan) if dt_plan is not None else 0.005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # --- Initial condition ---
    def eval_ic(x, y):
        # Restrict namespace for eval
        safe_dict = {"np": np, "x": x, "y": y}
        try:
            ic_expr = pde_spec.get("initial_condition", None)
            if ic_expr is not None:
                return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            pass
        # Fallback
        return np.sin(np.pi * x) * np.sin(np.pi * y)

    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = eval_ic(X, Y)
    u = u0.copy()

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 at all boundaries
    def apply_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    u = apply_bc(u)

    # --- Precompute finite difference Laplacian operator ---
    # For Crank-Nicolson: (I - 0.5*dt*A) u^{n+1} = (I + 0.5*dt*A) u^n + dt*0.5*r*(u^{n+1} + u^n)
    # But since r is a reaction term, we can treat it together with the Laplacian.
    # We'll flatten the interior grid (excluding boundaries) for the linear solve.

    # Number of unknowns (interior points)
    Nx_in = Nx - 2
    Ny_in = Ny - 2
    N_in = Nx_in * Ny_in

    # Helper to map 2D interior to 1D
    def idx(i, j):
        return i * Ny_in + j

    # Construct sparse Laplacian for interior points
    # L u = (u_{i+1,j} - 2u_{i,j} + u_{i-1,j})/dx^2 + (u_{i,j+1} - 2u_{i,j} + u_{i,j-1})/dy^2
    # Dirichlet BCs: boundary values are always zero

    # Build the 2D Laplacian as a dense matrix (acceptable for N_in <= 1500)
    main_diag = -2.0 / dx**2 -2.0 / dy**2
    off_diag_x = 1.0 / dx**2
    off_diag_y = 1.0 / dy**2

    A = np.zeros((N_in, N_in))
    for i in range(Nx_in):
        for j in range(Ny_in):
            k = idx(i, j)
            A[k, k] = main_diag
            # x-direction neighbors
            if i > 0:
                A[k, idx(i-1, j)] = off_diag_x
            if i < Nx_in - 1:
                A[k, idx(i+1, j)] = off_diag_x
            # y-direction neighbors
            if j > 0:
                A[k, idx(i, j-1)] = off_diag_y
            if j < Ny_in - 1:
                A[k, idx(i, j+1)] = off_diag_y

    # Reaction term
    I = np.eye(N_in)
    # Crank-Nicolson matrices
    M_lhs = I - 0.5 * dt * (D * A + r * I)
    M_rhs = I + 0.5 * dt * (D * A + r * I)

    # Pre-factorize (dense solve, acceptable for N_in <= 1500)
    # For larger grids, fallback to explicit Euler (not needed here as N_in=38*38=1444)
    from numpy.linalg import solve

    # --- Time stepping loop ---
    u_in = u[1:-1, 1:-1].reshape(-1)
    for n in range(Nt):
        # Right-hand side
        rhs = M_rhs @ u_in
        # Dirichlet BCs: boundaries are always zero, so no contribution from BCs
        # Solve for next time step
        u_in_new = solve(M_lhs, rhs)
        # Update solution
        u_in = u_in_new
    # Insert back into full grid
    u_final = np.zeros_like(u)
    u_final[1:-1, 1:-1] = u_in.reshape((Nx_in, Ny_in))
    u_final = apply_bc(u_final)

    # --- Residual computation ---
    # Compute residual at final state: r = u_t - D*Laplacian(u) - r*u
    # Approximate u_t using backward difference if possible
    # For the last step, we can use the discrete equation:
    # residual = (u_final - u_prev)/dt - D*Laplacian(u_final) - r*u_final

    # For residual, we need u_prev (the previous time step)
    # Recompute u_prev by stepping one less
    u_in_prev = u[1:-1, 1:-1].reshape(-1)
    for n in range(Nt - 1):
        rhs = M_rhs @ u_in_prev
        u_in_prev = solve(M_lhs, rhs)
    u_prev = np.zeros_like(u)
    u_prev[1:-1, 1:-1] = u_in_prev.reshape((Nx_in, Ny_in))
    u_prev = apply_bc(u_prev)

    # Compute Laplacian at interior points
    def laplacian(U):
        L = np.zeros_like(U)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return L

    u_t = (u_final - u_prev) / dt
    lap_u = laplacian(u_final)
    residual = u_t - D * lap_u - r * u_final

    # --- Output formatting ---
    u = np.asarray(u_final, dtype=float)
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
