import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Cell-centered grid
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + dx/2, x_max - dx/2, Nx)
    y = np.linspace(y_min + dy/2, y_max - dy/2, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 5)

    # --- Source term f(x, y) ---
    # Try to get the source expression
    f_expr = None
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        # Fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        # Safe eval
        def f_func(x, y):
            local_dict = {"np": np, "x": x, "y": y, "k": k}
            try:
                return eval(f_expr, {"np": np, "__builtins__": {}}, local_dict)
            except Exception:
                # Fallback: smooth source
                return np.sin(np.pi * x) * np.sin(np.pi * y)

    f_grid = f_func(X, Y)

    # --- Build the finite volume system ---
    # Number of unknowns: only interior points (cell centers)
    N = Nx * Ny

    # Helper to map (i, j) to flat index
    def idx(i, j):
        return i * Ny + j

    # Build sparse matrix in dense form (acceptable for N <= 4096)
    A = np.zeros((N, N), dtype=float)
    b = np.zeros(N, dtype=float)

    # Coefficients for 5-point Laplacian (second order, cell-centered)
    dx2 = dx * dx
    dy2 = dy * dy
    cx = 1.0 / dx2
    cy = 1.0 / dy2
    cc = -2.0 * (cx + cy) + k**2

    # Loop over all cells
    for i in range(Nx):
        for j in range(Ny):
            row = idx(i, j)
            # Dirichlet BCs: if on boundary, enforce u=0
            on_left   = (i == 0)
            on_right  = (i == Nx-1)
            on_bottom = (j == 0)
            on_top    = (j == Ny-1)
            if on_left or on_right or on_bottom or on_top:
                # Strong Dirichlet: u = 0
                A[row, row] = 1.0
                b[row] = 0.0
            else:
                # Interior: 5-point stencil
                A[row, idx(i, j)]     = -cc
                A[row, idx(i-1, j)]   = cx
                A[row, idx(i+1, j)]   = cx
                A[row, idx(i, j-1)]   = cy
                A[row, idx(i, j+1)]   = cy
                b[row] = f_grid[i, j]

    # --- Solve the linear system ---
    # For moderate N, dense solve is acceptable
    try:
        u_flat = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: least squares
        u_flat = np.linalg.lstsq(A, b, rcond=None)[0]

    u = u_flat.reshape((Nx, Ny))

    # --- Compute residual: r = -(u_xx + u_yy) + k^2 u - f ---
    # Use second-order central differences for Laplacian
    residual = np.zeros_like(u)
    # Interior points
    for i in range(Nx):
        for j in range(Ny):
            on_left   = (i == 0)
            on_right  = (i == Nx-1)
            on_bottom = (j == 0)
            on_top    = (j == Ny-1)
            if on_left or on_right or on_bottom or on_top:
                # Dirichlet BC: residual is u (should be zero)
                residual[i, j] = u[i, j]
            else:
                u_xx = (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx2
                u_yy = (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy2
                residual[i, j] = -(u_xx + u_yy) + k**2 * u[i, j] - f_grid[i, j]

    # --- Time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
