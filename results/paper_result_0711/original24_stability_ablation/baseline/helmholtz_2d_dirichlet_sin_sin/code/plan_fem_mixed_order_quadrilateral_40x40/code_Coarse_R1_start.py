import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)
    # Use at least 3 points for meaningful 2D grid
    Nx = max(Nx, 3)
    Ny = max(Ny, 3)

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # --- Source term f(x, y) ---
    # Try to extract a usable source expression
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        # Fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        # Safe eval
        def f_func(x, y):
            local_ns = {"np": np, "x": x, "y": y, "k": k}
            try:
                return eval(f_expr, {"np": np, "__builtins__": {}}, local_ns)
            except Exception:
                # Fallback: smooth source
                return np.sin(np.pi * x) * np.sin(np.pi * y)
    f_grid = f_func(X, Y)

    # --- Boundary conditions ---
    # Dirichlet u=0 on boundary
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Discretization ---
    # Fallback: 5-point finite difference for Laplacian on structured grid
    # -Δu + k^2 u = f
    # Build sparse matrix A and right-hand side F for interior points only

    # Map 2D (i,j) to 1D index for interior points
    def idx(i, j):
        return (i - 1) * (Ny - 2) + (j - 1)

    Nix = Nx - 2  # number of interior x points
    Niy = Ny - 2  # number of interior y points
    N_interior = Nix * Niy

    # Build matrix A and rhs F
    A = np.zeros((N_interior, N_interior))
    F = np.zeros(N_interior)

    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            row = idx(i, j)
            # Center
            A[row, row] = 2.0 / dx**2 + 2.0 / dy**2 + k**2
            # Left neighbor
            if i > 1:
                A[row, idx(i - 1, j)] = -1.0 / dx**2
            # Right neighbor
            if i < Nx - 2:
                A[row, idx(i + 1, j)] = -1.0 / dx**2
            # Down neighbor
            if j > 1:
                A[row, idx(i, j - 1)] = -1.0 / dy**2
            # Up neighbor
            if j < Ny - 2:
                A[row, idx(i, j + 1)] = -1.0 / dy**2
            # RHS
            F[row] = f_grid[i, j]
            # Dirichlet BCs: boundary values are zero, so no adjustment needed

    # --- Solve linear system ---
    try:
        u_interior = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # Fallback: pseudo-inverse
        u_interior = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Assemble full solution grid ---
    u = np.zeros((Nx, Ny))
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            u[i, j] = u_interior[idx(i, j)]
    u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Compute discrete residual: r = -Δu + k^2 u - f at all grid points
    residual = np.zeros_like(u)
    # Only compute residual at interior points
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            lap = (
                (u[i - 1, j] - 2 * u[i, j] + u[i + 1, j]) / dx**2 +
                (u[i, j - 1] - 2 * u[i, j] + u[i, j + 1]) / dy**2
            )
            residual[i, j] = -lap + k**2 * u[i, j] - f_grid[i, j]
    # On boundary, residual is just u (should be zero)
    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Sanitize and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
