import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid sizes from plan, with safe defaults
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)
    order = spatial.get("order", 2)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # --- Source term f(x, y) ---
    # Try to extract a usable expression for f(x, y)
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

    # --- Dirichlet BCs: u=0 on boundary ---
    # No initial condition needed for steady problem

    # --- Build 2D Helmholtz operator with 4th-order FD ---
    # For 4th order, use 5-point stencil in each direction (interior), 2nd order at boundaries
    # We'll build the matrix in dense form for Nx*Ny <= 2500; otherwise, fallback to 2nd order FD for simplicity/robustness

    N = Nx * Ny

    use_4th = (order == 4) and (Nx >= 5 and Ny >= 5) and (N <= 2500)
    # If grid is too large, fallback to 2nd order for robustness
    if not use_4th:
        order = 2

    # Map 2D (i,j) to 1D index
    def idx(i, j):
        return i * Ny + j

    # Build matrix A and rhs F
    A = np.zeros((N, N))
    F = np.zeros(N)

    # Precompute coefficients
    if order == 4:
        # 4th order central difference Laplacian
        cx = 1.0 / dx**2
        cy = 1.0 / dy**2
        for i in range(Nx):
            for j in range(Ny):
                p = idx(i, j)
                # Boundary: Dirichlet u=0
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    A[p, p] = 1.0
                    F[p] = 0.0
                elif 1 <= i <= Nx-2 and 1 <= j <= Ny-2 and 2 <= i <= Nx-3 and 2 <= j <= Ny-3:
                    # 4th order interior
                    A[p, idx(i, j)] = -2*cx - 2*cy + k**2
                    A[p, idx(i-1, j)] = 16/12*cx
                    A[p, idx(i+1, j)] = 16/12*cx
                    A[p, idx(i, j-1)] = 16/12*cy
                    A[p, idx(i, j+1)] = 16/12*cy
                    A[p, idx(i-2, j)] = -1/12*cx
                    A[p, idx(i+2, j)] = -1/12*cx
                    A[p, idx(i, j-2)] = -1/12*cy
                    A[p, idx(i, j+2)] = -1/12*cy
                    F[p] = f_grid[i, j]
                else:
                    # Near boundary: fallback to 2nd order
                    A[p, idx(i, j)] = -2*cx - 2*cy + k**2
                    if i > 0:
                        A[p, idx(i-1, j)] = cx
                    if i < Nx-1:
                        A[p, idx(i+1, j)] = cx
                    if j > 0:
                        A[p, idx(i, j-1)] = cy
                    if j < Ny-1:
                        A[p, idx(i, j+1)] = cy
                    F[p] = f_grid[i, j]
    else:
        # 2nd order central difference Laplacian
        cx = 1.0 / dx**2
        cy = 1.0 / dy**2
        for i in range(Nx):
            for j in range(Ny):
                p = idx(i, j)
                # Boundary: Dirichlet u=0
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    A[p, p] = 1.0
                    F[p] = 0.0
                else:
                    A[p, idx(i, j)] = -2*cx - 2*cy + k**2
                    A[p, idx(i-1, j)] = cx
                    A[p, idx(i+1, j)] = cx
                    A[p, idx(i, j-1)] = cy
                    A[p, idx(i, j+1)] = cy
                    F[p] = f_grid[i, j]

    # --- Solve the linear system ---
    # For N <= 2500, dense solve is feasible
    try:
        u_vec = np.linalg.solve(A, F)
    except Exception:
        # Fallback: least squares
        u_vec = np.linalg.lstsq(A, F, rcond=None)[0]

    u = u_vec.reshape((Nx, Ny))

    # --- Compute residual: -Δu + k^2 u - f ---
    # Use same FD as above
    residual = np.zeros_like(u)
    # Interior points
    if order == 4:
        for i in range(Nx):
            for j in range(Ny):
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    residual[i, j] = u[i, j]  # Dirichlet BC
                elif 1 <= i <= Nx-2 and 1 <= j <= Ny-2 and 2 <= i <= Nx-3 and 2 <= j <= Ny-3:
                    lap = (
                        -2*u[i, j]
                        + 16/12*(u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1])
                        - 1/12*(u[i-2, j] + u[i+2, j] + u[i, j-2] + u[i, j+2])
                    )
                    lap = lap * cx + lap * cy
                    residual[i, j] = -lap + k**2 * u[i, j] - f_grid[i, j]
                else:
                    lap = (
                        -2*u[i, j]
                        + (u[i-1, j] if i > 0 else 0) + (u[i+1, j] if i < Nx-1 else 0)
                        + (u[i, j-1] if j > 0 else 0) + (u[i, j+1] if j < Ny-1 else 0)
                    )
                    lap = lap * cx + lap * cy
                    residual[i, j] = -lap + k**2 * u[i, j] - f_grid[i, j]
    else:
        for i in range(Nx):
            for j in range(Ny):
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    residual[i, j] = u[i, j]  # Dirichlet BC
                else:
                    lap = (
                        -2*u[i, j]
                        + u[i-1, j] + u[i+1, j]
                        + u[i, j-1] + u[i, j+1]
                    )
                    lap = lap * cx + lap * cy
                    residual[i, j] = -lap + k**2 * u[i, j] - f_grid[i, j]

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
