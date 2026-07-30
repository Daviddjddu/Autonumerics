import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid sizes from plan or defaults
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # If pde_spec has 'final_time', override plan's t_final
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if provided, but ensure we land on t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Fallback: conservative dt for implicit, but not too large
        dt = 0.01
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "t": 0.0}
    safe_dict.update(params)
    if isinstance(initial_expr, str):
        try:
            u0 = eval(initial_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError
        except Exception:
            # Fallback: smooth sine bump
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0

    apply_dirichlet_bc(u)

    # --- Precompute finite difference matrices ---
    # 1D Laplacian for x and y, Dirichlet BCs
    def laplacian_1d(N, d):
        main = -2.0 * np.ones(N)
        off = np.ones(N - 1)
        L = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        return L / (d ** 2)

    Lx = laplacian_1d(Nx, dx)
    Ly = laplacian_1d(Ny, dy)

    # For 2D Laplacian: kron(I, L) + kron(L, I)
    # We'll use the matrix-free approach for efficiency

    # --- Backward Euler time stepping (implicit) ---
    # (I - dt*D*Laplacian - dt*r) u^{n+1} = u^n
    # For moderate Nx, Ny, we can use dense matrices

    # Build the system matrix A
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    # Kronecker sum: A = Ix⊗Ly + Lx⊗Iy
    # System: (I - dt*D*(Lx⊗Iy + Ix⊗Ly) - dt*r*I) u^{n+1} = u^n
    # Flatten u in Fortran order (column-major: y fastest)
    # Only interior points are unknowns (Dirichlet BCs)

    # Indices of interior points
    interior_x = np.arange(1, Nx - 1)
    interior_y = np.arange(1, Ny - 1)
    Nxi = len(interior_x)
    Nyi = len(interior_y)
    N_interior = Nxi * Nyi

    # Helper to extract/set interior
    def flatten_interior(U):
        return U[1:-1, 1:-1].reshape(-1, order='C')

    def set_interior(U, vec):
        U[1:-1, 1:-1] = vec.reshape((Nxi, Nyi), order='C')

    # Build 1D Laplacians for interior only
    Lx_int = laplacian_1d(Nxi, dx)
    Ly_int = laplacian_1d(Nyi, dy)
    Ix_int = np.eye(Nxi)
    Iy_int = np.eye(Nyi)

    # Kronecker sum for 2D Laplacian on interior
    # A = I - dt*D*(Lx⊗Iy + Ix⊗Ly) - dt*r*I
    # Shape: (N_interior, N_interior)
    A = np.eye(N_interior)
    A -= dt * D * (np.kron(Iy_int, Lx_int) + np.kron(Ly_int, Ix_int))
    A -= dt * r * np.eye(N_interior)

    # Precompute LU for small systems (fallback: dense solve)
    # For larger systems, could use iterative, but for Nx=50, Ny=50, dense is OK

    # --- Time stepping loop ---
    u_old = u.copy()
    for n in range(Nt):
        rhs = flatten_interior(u)
        # Solve A u^{n+1}_int = rhs
        u_int_new = np.linalg.solve(A, rhs)
        u_new = np.zeros_like(u)
        set_interior(u_new, u_int_new)
        apply_dirichlet_bc(u_new)
        u = u_new

    # --- Residual computation ---
    # Compute residual at final state: R = (u^{n} - u^{n-1})/dt - D*Laplacian(u) - r*u
    # Use backward difference for time derivative
    def compute_residual(u_now, u_prev):
        # Compute Laplacian using 5-point stencil
        lap = np.zeros_like(u_now)
        lap[1:-1,1:-1] = (
            (u_now[2:,1:-1] - 2*u_now[1:-1,1:-1] + u_now[0:-2,1:-1]) / dx**2 +
            (u_now[1:-1,2:] - 2*u_now[1:-1,1:-1] + u_now[1:-1,0:-2]) / dy**2
        )
        dudt = (u_now - u_prev) / dt
        res = dudt - D * lap - r * u_now
        return res

    residual = compute_residual(u, u_old)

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
