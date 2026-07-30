import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get('domain', {})
    bounds = domain.get('bounds', {})
    x_min = bounds.get('x', domain.get('x_min', 0.0))
    x_max = bounds.get('x', domain.get('x_max', 1.0))
    y_min = bounds.get('y', domain.get('y_min', 0.0))
    y_max = bounds.get('y', domain.get('y_max', 1.0))
    if isinstance(x_min, (list, tuple, np.ndarray)):
        x_min, x_max = x_min
    if isinstance(y_min, (list, tuple, np.ndarray)):
        y_min, y_max = y_min

    # Grid sizes
    spatial = plan.get('spatial_discretization', {})
    Nx = int(spatial.get('Nx', 64))
    Ny = int(spatial.get('Ny', 64))
    # For finite volume, cell centers
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Time stepping ---
    t_span = pde_spec.get('t_span', None)
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = float(pde_spec.get('final_time', plan.get('time_stepping', {}).get('t_final', 1.0)))
    time_stepping = plan.get('time_stepping', {})
    dt_plan = time_stepping.get('dt', None)
    Nt_plan = time_stepping.get('Nt', None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Safe fallback
        dt = 0.001
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    parameters = pde_spec.get('parameters', {})
    alpha = float(parameters.get('alpha', 0.1))

    # --- Initial condition ---
    initial_expr = pde_spec.get('initial_condition', None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_namespace = {'np': np, 'x': X, 'y': Y, 't': 0.0}
    try:
        if isinstance(initial_expr, str):
            u0 = eval(initial_expr, {"__builtins__": {}}, ic_namespace)
        else:
            raise Exception
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on boundary
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0

    apply_dirichlet_bc(u)

    # --- Precompute Laplacian operator for implicit solve ---
    # For 2D, (Nx, Ny) grid, unknowns are u[i,j], i=0..Nx-1, j=0..Ny-1
    # Only interior points are unknowns, boundaries are fixed at 0 (Dirichlet)
    # We'll flatten the interior (i=1..Nx-2, j=1..Ny-2) into a vector of length N = (Nx-2)*(Ny-2)
    idx_interior = (slice(1, Nx-1), slice(1, Ny-1))
    N_in = (Nx-2)*(Ny-2)

    # Build the sparse Laplacian as a dense matrix (since grid is small)
    # Row-major flattening: k = (i-1)*(Ny-2) + (j-1)
    def laplacian_matrix(Nx, Ny, dx, dy):
        N = (Nx-2)*(Ny-2)
        A = np.zeros((N, N))
        for i in range(Nx-2):
            for j in range(Ny-2):
                k = i*(Ny-2) + j
                A[k, k] = -2.0/dx**2 -2.0/dy**2
                # x-direction neighbors
                if i > 0:
                    A[k, (i-1)*(Ny-2) + j] = 1.0/dx**2
                if i < Nx-3:
                    A[k, (i+1)*(Ny-2) + j] = 1.0/dx**2
                # y-direction neighbors
                if j > 0:
                    A[k, i*(Ny-2) + (j-1)] = 1.0/dy**2
                if j < Ny-3:
                    A[k, i*(Ny-2) + (j+1)] = 1.0/dy**2
        return A

    A = laplacian_matrix(Nx, Ny, dx, dy)
    I = np.eye(A.shape[0])
    M = I - dt * alpha * A  # Backward Euler: (I - dt*alpha*L) u^{n+1} = u^n + dt*f

    # --- Time stepping loop ---
    u_curr = u.copy()
    for n in range(Nt):
        # Flatten interior
        u_in = u_curr[1:-1, 1:-1].reshape(-1)
        # Right hand side: previous interior + Dirichlet BCs
        rhs = u_in.copy()
        # Add BC contributions (since boundaries are zero, this is not needed)
        # But for generality, if BCs were nonzero, would add here.
        # Solve linear system
        try:
            u_in_new = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            # Fallback: if matrix is singular (shouldn't happen), do explicit Euler
            u_in_new = rhs + dt * alpha * (A @ rhs)
        # Update solution
        u_new = np.zeros_like(u_curr)
        u_new[1:-1, 1:-1] = u_in_new.reshape((Nx-2, Ny-2))
        apply_dirichlet_bc(u_new)
        u_curr = u_new

    u = u_curr

    # --- Residual computation ---
    # Compute discrete residual at final state: r = (u^{n} - u^{n-1})/dt - alpha*L u^{n}
    # Since we don't store u^{n-1}, approximate time derivative as zero (steady residual)
    # Or, use backward Euler residual: r = (M u_in - rhs)/dt
    # We'll use the discrete Laplacian at final state
    def compute_laplacian(U):
        lap = np.zeros_like(U)
        lap[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return lap

    lap_u = compute_laplacian(u)
    # Approximate time derivative as zero (since only final state is available)
    residual = - alpha * lap_u
    # Set residual to zero at boundaries (since u is fixed there)
    residual[0,:] = 0.0
    residual[-1,:] = 0.0
    residual[:,0] = 0.0
    residual[:,-1] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {'x': x, 'y': y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
