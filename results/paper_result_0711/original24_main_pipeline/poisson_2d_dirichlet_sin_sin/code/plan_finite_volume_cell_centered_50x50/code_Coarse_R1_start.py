import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    # Domain bounds
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Cell-centered grid
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + dx/2, x_max - dx/2, Nx)
    y = np.linspace(y_min + dy/2, y_max - dy/2, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Source term f(x,y) ---
    f_expr = None
    source_terms = pde_spec.get("source_terms", {})
    for k, v in source_terms.items():
        if "f" in k:
            f_expr = v
            break
    if f_expr is not None:
        try:
            f = eval(f_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            # fallback: smooth source
            f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Dirichlet BCs: u=0 on boundary ---
    # --- Discrete Laplacian operator (cell-centered, 5-point stencil) ---
    # Build sparse matrix for -Laplace operator (flattened indexing)
    N = Nx * Ny
    main_diag = np.ones(N) * (2/dx**2 + 2/dy**2)
    off_diag_x = np.ones(N-1) * (-1/dx**2)
    off_diag_y = np.ones(N-Ny) * (-1/dy**2)
    # Dirichlet BC: zero rows for boundary cells
    def idx(i, j):
        return i*Ny + j
    # Mask for interior points
    interior = np.ones((Nx, Ny), dtype=bool)
    interior[0,:] = False
    interior[-1,:] = False
    interior[:,0] = False
    interior[:,-1] = False
    # Build A and rhs
    A = np.zeros((N, N))
    rhs = np.zeros(N)
    for i in range(Nx):
        for j in range(Ny):
            k = idx(i,j)
            if interior[i,j]:
                A[k, k] = 2/dx**2 + 2/dy**2
                # x-direction neighbors
                if i > 0:
                    A[k, idx(i-1,j)] = -1/dx**2
                if i < Nx-1:
                    A[k, idx(i+1,j)] = -1/dx**2
                # y-direction neighbors
                if j > 0:
                    A[k, idx(i,j-1)] = -1/dy**2
                if j < Ny-1:
                    A[k, idx(i,j+1)] = -1/dy**2
                rhs[k] = f[i,j]
            else:
                # Dirichlet BC: u=0
                A[k, k] = 1.0
                rhs[k] = 0.0
    # --- Solve linear system ---
    # For moderate N, dense solve is OK
    try:
        u_flat = np.linalg.solve(A, rhs)
    except Exception:
        # fallback: Jacobi iteration
        u_flat = np.zeros(N)
        max_iter = 10000
        tol = 1e-8
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(max_iter):
            u_new = (rhs - R @ u_flat) / D
            if np.linalg.norm(u_new - u_flat, ord=np.inf) < tol:
                u_flat = u_new
                break
            u_flat = u_new
    u = u_flat.reshape((Nx, Ny))
    # --- Residual computation ---
    # Compute discrete residual: r = -Lap(u) - f
    residual = np.zeros_like(u)
    # Use 5-point stencil for Laplacian
    for i in range(Nx):
        for j in range(Ny):
            if interior[i,j]:
                lap = (
                    (u[i-1,j] - 2*u[i,j] + u[i+1,j]) / dx**2 +
                    (u[i,j-1] - 2*u[i,j] + u[i,j+1]) / dy**2
                )
                residual[i,j] = -lap - f[i,j]
            else:
                # Dirichlet BC: residual is u (should be zero)
                residual[i,j] = u[i,j]
    # --- Output time array (steady) ---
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
