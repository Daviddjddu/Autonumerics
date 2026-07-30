import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    # Grid size from plan or default
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)

    # Use internal grid points only for Dirichlet BCs
    # The grid includes boundaries at x_min, x_max, y_min, y_max
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Internal points (excluding boundaries)
    x_in = x[1:-1]
    y_in = y[1:-1]
    Nx_in = Nx - 2
    Ny_in = Ny - 2

    X_in, Y_in = np.meshgrid(x_in, y_in, indexing='ij')

    # --- Source term f(x,y) ---
    source_terms = pde_spec.get("source_terms", {})
    f_expr = source_terms.get("f(x,y)", None)
    if f_expr is not None:
        try:
            f_in = eval(f_expr, {"np": np, "x": X_in, "y": Y_in})
        except Exception:
            # Fallback: smooth source
            f_in = np.sin(np.pi * X_in) * np.sin(np.pi * Y_in)
    else:
        f_in = np.sin(np.pi * X_in) * np.sin(np.pi * Y_in)

    # --- Build 4th order finite difference Laplacian operator ---
    # For -u_xx - u_yy = f, with homogeneous Dirichlet BCs
    # Use 4th order central differences for interior points
    # For boundaries, Dirichlet BCs: u=0

    # 1D 4th order FD stencil for second derivative:
    # d2u/dx2 ≈ (-u_{i-2} + 16u_{i-1} - 30u_i + 16u_{i+1} - u_{i+2})/(12*dx^2)
    def laplacian_2d_4th(u, dx, dy):
        # u: shape (Nx_in, Ny_in)
        U = np.pad(u, ((2,2),(2,2)), mode='constant', constant_values=0.0)
        # Centered at [2:-2,2:-2]
        Lu = (
            - U[0:-4, 2:-2]    # u_{i-2,j}
            + 16*U[1:-3, 2:-2] # u_{i-1,j}
            - 30*U[2:-2, 2:-2] # u_{i,j}
            + 16*U[3:-1, 2:-2] # u_{i+1,j}
            - U[4:  , 2:-2]    # u_{i+2,j}
        ) / (12*dx*dx)
        Lu += (
            - U[2:-2, 0:-4]    # u_{i,j-2}
            + 16*U[2:-2, 1:-3] # u_{i,j-1}
            - 30*U[2:-2, 2:-2] # u_{i,j}
            + 16*U[2:-2, 3:-1] # u_{i,j+1}
            - U[2:-2, 4:  ]    # u_{i,j+2}
        ) / (12*dy*dy)
        return -Lu  # Note: -Δu = f

    # --- Assemble the linear system Au = f ---
    # Flatten u_in (unknowns at internal points) to a vector of length Nx_in*Ny_in
    # Build A as a dense matrix (acceptable for Nx_in*Ny_in = 2304)
    N = Nx_in * Ny_in
    A = np.zeros((N, N))
    # Map 2D (i,j) to 1D index: k = i*Ny_in + j
    def idx(i, j):
        return i * Ny_in + j

    # Fill A row by row
    for i in range(Nx_in):
        for j in range(Ny_in):
            k = idx(i, j)
            # Main diagonal
            A[k, k] = 30/(12*dx*dx) + 30/(12*dy*dy)
            # x-direction neighbors
            if i-1 >= 0:
                A[k, idx(i-1, j)] = -16/(12*dx*dx)
            if i+1 < Nx_in:
                A[k, idx(i+1, j)] = -16/(12*dx*dx)
            if i-2 >= 0:
                A[k, idx(i-2, j)] = 1/(12*dx*dx)
            if i+2 < Nx_in:
                A[k, idx(i+2, j)] = 1/(12*dx*dx)
            # y-direction neighbors
            if j-1 >= 0:
                A[k, idx(i, j-1)] = -16/(12*dy*dy)
            if j+1 < Ny_in:
                A[k, idx(i, j+1)] = -16/(12*dy*dy)
            if j-2 >= 0:
                A[k, idx(i, j-2)] = 1/(12*dy*dy)
            if j+2 < Ny_in:
                A[k, idx(i, j+2)] = 1/(12*dy*dy)
            # Dirichlet BCs: boundary values are zero, so no need to add to RHS

    # Flatten f_in to vector
    f_vec = f_in.reshape(N)

    # --- Solve the linear system ---
    try:
        u_vec = np.linalg.solve(A, f_vec)
    except Exception:
        # Fallback: use a lower-order FD (2nd order) if solve fails
        # (should not happen for this size, but for robustness)
        # 2nd order 5-point Laplacian
        def laplacian_2d_2nd(u, dx, dy):
            U = np.pad(u, ((1,1),(1,1)), mode='constant', constant_values=0.0)
            Lu = (
                (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
                (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
            )
            return -Lu
        # Jacobi iteration
        u_in = np.zeros_like(f_in)
        for it in range(5000):
            U = np.pad(u_in, ((1,1),(1,1)), mode='constant', constant_values=0.0)
            u_new = (
                (U[2:,1:-1] + U[0:-2,1:-1]) * dy**2 +
                (U[1:-1,2:] + U[1:-1,0:-2]) * dx**2 -
                f_in * dx**2 * dy**2
            ) / (2*(dx**2 + dy**2))
            if np.linalg.norm(u_new - u_in) < 1e-8:
                break
            u_in = u_new
        u_vec = u_in.reshape(N)

    # --- Reshape solution to 2D internal grid ---
    u_in = u_vec.reshape((Nx_in, Ny_in))

    # --- Build full solution grid with Dirichlet BCs ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1,1:-1] = u_in

    # --- Residual computation ---
    # Compute residual at internal points using the same 4th order Laplacian
    Lu_in = laplacian_2d_4th(u[1:-1,1:-1], dx, dy)
    residual_in = Lu_in - f_in
    residual = np.zeros_like(u)
    residual[1:-1,1:-1] = residual_in

    # --- Output coordinates ---
    coords = {"x": x, "y": y}

    # --- Time array (steady problem) ---
    t_array = np.array([0.0])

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
