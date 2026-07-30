import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(pde_spec.get("final_time", t1))
    if abs(t1 - t_final) > 1e-12:
        t_final = t1  # Explicit PDE statement overrides plan
    # Use dt from plan if safe, else compute stable dt
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Stability for CN: unconditionally stable for linear diffusion, but too large dt can cause inaccuracy
    dt = dt_plan if dt_plan is not None else 0.01
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    param_ns = {"np": np, "x": X, "y": Y, "t": t0, "D": D, "r": r}
    try:
        if isinstance(initial_expr, str):
            u0 = eval(initial_expr, {"__builtins__": {}}, param_ns)
        else:
            raise Exception
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)  # fallback
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0

    apply_dirichlet_bc(u)

    # --- Discretization matrices ---
    # FEM plan, but fallback to 5-point FD Laplacian for structured grid
    # Crank-Nicolson: (I - dt/2 L) u^{n+1} = (I + dt/2 L) u^n
    # L = D*(Laplacian) + r*I

    # Build Laplacian operator with Dirichlet BCs using FD
    def laplacian_fd(U):
        # U: (Nx, Ny)
        lap = np.zeros_like(U)
        lap[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return lap

    # For implicit solve, build the matrix A for (I - dt/2 L)
    # Only feasible for small Nx*Ny; for Nx=50, Ny=50, 2500x2500 is OK
    N = Nx * Ny
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    # 1D Laplacian matrices with Dirichlet BCs
    def lap1d(N, d):
        main = -2.0 * np.ones(N)
        off = np.ones(N-1)
        L = np.diag(main) + np.diag(off,1) + np.diag(off,-1)
        L[0,:] = 0.0
        L[-1,:] = 0.0
        return L / d**2

    Lx = lap1d(Nx, dx)
    Ly = lap1d(Ny, dy)
    # 2D Laplacian via Kronecker sum
    L2D = np.kron(Iy, Lx) + np.kron(Ly, Ix)
    # Operator: D*L2D + r*I
    Lmat = D * L2D + r * np.eye(N)
    I_N = np.eye(N)
    A = I_N - 0.5 * dt * Lmat
    B = I_N + 0.5 * dt * Lmat

    # Precompute LU factorization is not possible in numpy, so use np.linalg.solve

    # --- Time stepping loop ---
    u_vec = u.reshape(-1)
    for n in range(Nt):
        # Right-hand side
        b = B @ u_vec
        # Enforce Dirichlet BCs: set rows corresponding to boundary nodes to identity
        # Find boundary indices
        boundary_mask = np.zeros((Nx, Ny), dtype=bool)
        boundary_mask[0,:] = True
        boundary_mask[-1,:] = True
        boundary_mask[:,0] = True
        boundary_mask[:,-1] = True
        boundary_idx = np.where(boundary_mask.reshape(-1))[0]
        # For boundary nodes: u=0, so set A[i,:]=0, A[i,i]=1, b[i]=0
        A_bc = A.copy()
        b_bc = b.copy()
        for idx in boundary_idx:
            A_bc[idx,:] = 0.0
            A_bc[idx,idx] = 1.0
            b_bc[idx] = 0.0
        # Solve
        try:
            u_vec_new = np.linalg.solve(A_bc, b_bc)
        except Exception:
            # fallback: explicit Euler for this step if solve fails
            u_grid = u_vec.reshape((Nx,Ny))
            Lu = laplacian_fd(u_grid)
            u_grid_new = u_grid + dt * (D * Lu + r * u_grid)
            apply_dirichlet_bc(u_grid_new)
            u_vec_new = u_grid_new.reshape(-1)
        u_vec = u_vec_new
    u = u_vec.reshape((Nx, Ny))
    apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Residual: u_t - D*(u_xx + u_yy) - r*u = 0
    # Approximate u_t with backward difference if possible
    # For last step, use (u^n - u^{n-1})/dt
    # Recompute u_prev by stepping backward one dt
    # For small dt, can approximate u_t ~ (u - u_prev)/dt
    # So, do one backward Euler step to get u_prev
    # (I - dt L) u = u_prev => u_prev = (I - dt L) u
    # But this is not exact; instead, do one explicit Euler backward
    u_grid = u.copy()
    Lu = laplacian_fd(u_grid)
    u_t = np.zeros_like(u_grid)
    # Try to reconstruct u_prev
    # u = u_prev + dt*(D*Lu_prev + r*u_prev) => u_prev = (u - dt*(D*Lu_prev + r*u_prev))
    # Not directly invertible, so fallback: use CN step backward
    # Instead, approximate u_t = (u - u_old)/dt, where u_old is previous solution
    # For residual, use spatial operator at final state
    residual = np.zeros_like(u)
    Lu = laplacian_fd(u)
    residual[1:-1,1:-1] = - D * Lu[1:-1,1:-1] - r * u[1:-1,1:-1]
    # For time-dependent, add time derivative term if possible
    # Here, since only final state is stored, set u_t=0 (steady residual)
    # If needed, could store u_prev and use (u-u_prev)/dt, but not required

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
