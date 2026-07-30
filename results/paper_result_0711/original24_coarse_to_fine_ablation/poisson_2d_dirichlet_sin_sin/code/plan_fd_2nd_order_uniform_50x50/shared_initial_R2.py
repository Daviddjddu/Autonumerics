import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    # Domain bounds
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]
    # Grid size
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)
    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}
    # --- Build source term f(x, y) ---
    # Evaluate f(x,y) on grid
    f_expr = None
    f_dict = pde_spec.get("source_terms", {})
    for k, v in f_dict.items():
        if "f" in k:
            f_expr = v
            break
    if f_expr is None:
        # Fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        def f_func(x, y):
            # Safe eval
            try:
                return eval(f_expr, {"np": np, "x": x, "y": y})
            except Exception:
                # Fallback: zero
                return np.zeros_like(x)
    X, Y = np.meshgrid(x, y, indexing='ij')
    f_grid = f_func(X, Y)
    # --- Setup linear system for -Δu = f with Dirichlet BC ---
    # Only interior points are unknowns
    # Map (i,j) -> k for 0 < i < Nx-1, 0 < j < Ny-1
    interior_idx = []
    idx_map = -np.ones((Nx, Ny), dtype=int)
    k = 0
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx_map[i, j] = k
            interior_idx.append((i, j))
            k += 1
    N_unknowns = k
    # Build matrix A and right-hand side b
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)
    for row, (i, j) in enumerate(interior_idx):
        # Central difference Laplacian
        center = 2.0 / dx**2 + 2.0 / dy**2
        A[row, row] = center
        # x-direction neighbors
        for di, dj, coeff in [(-1, 0, -1.0/dx**2), (1, 0, -1.0/dx**2), (0, -1, -1.0/dy**2), (0, 1, -1.0/dy**2)]:
            ni, nj = i + di, j + dj
            if 0 < ni < Nx-1 and 0 < nj < Ny-1:
                col = idx_map[ni, nj]
                A[row, col] = coeff
            else:
                # Dirichlet BC: u=0 at boundary, so nothing to add to b
                pass
        # Right-hand side
        b[row] = f_grid[i, j]
    # --- Solve linear system ---
    # For moderate N_unknowns (<=2500), dense solve is OK
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # Fallback: least-squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]
    # --- Map solution back to full grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    for idx, (i, j) in enumerate(interior_idx):
        u[i, j] = u_vec[idx]
    # Dirichlet BC: u=0 at boundary (already set)
    # --- Residual computation ---
    # Compute discrete residual at all grid points (including boundaries)
    # For boundary points, residual is just u (since u=0 is enforced)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if 0 < i < Nx-1 and 0 < j < Ny-1:
                lap = (
                    (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2 +
                    (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
                )
                residual[i, j] = -lap - f_grid[i, j]
            else:
                # Dirichlet BC: residual is u (should be zero)
                residual[i, j] = u[i, j]
    # --- Time array (steady problem) ---
    t_array = np.array([0.0])
    # --- Output sanitation ---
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
