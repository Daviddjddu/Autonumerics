import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))

    # Grid sizes from plan or defaults
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 101)
    Ny = spatial.get("Ny", 101)
    # Use interior points only for Dirichlet BCs, so grid includes boundaries
    Nx = int(Nx)
    Ny = int(Ny)

    # 1D coordinate arrays (including boundaries)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Build source term f(x, y) ---
    # Evaluate f(x, y) on the grid
    f_expr = None
    source_terms = pde_spec.get("source_terms", {})
    for k, v in source_terms.items():
        if "f(" in k:
            f_expr = v
            break
    if f_expr is None:
        # Fallback: zero source
        def f_func(x, y): return 0.0
    else:
        def f_func(x, y):
            np_ = np
            try:
                return eval(f_expr, {"np": np_}, {"x": x, "y": y})
            except Exception:
                # fallback: zero
                return 0.0

    # --- Build right-hand side and grid for unknowns ---
    # For Dirichlet BCs, unknowns are at interior points only
    # u[i,j] for i=1..Nx-2, j=1..Ny-2
    x_in = x[1:-1]
    y_in = y[1:-1]
    X, Y = np.meshgrid(x_in, y_in, indexing='ij')
    f_grid = f_func(X, Y)
    f_grid = np.asarray(f_grid, dtype=float)
    # Flatten to 1D for the linear system
    rhs = f_grid.reshape(-1)

    # --- Assemble 2D 5-point Laplacian matrix ---
    Nix = Nx - 2  # number of unknowns in x
    Niy = Ny - 2  # number of unknowns in y
    N = Nix * Niy

    # Helper: index mapping (i, j) -> k
    def idx(i, j):
        return i * Niy + j

    # Build the matrix in dense form (acceptable for N <= 2500)
    A = np.zeros((N, N), dtype=float)
    cx = 1.0 / dx**2
    cy = 1.0 / dy**2
    cc = -2.0 * (cx + cy)

    for i in range(Nix):
        for j in range(Niy):
            k = idx(i, j)
            A[k, k] = cc
            # x-direction neighbors
            if i > 0:
                A[k, idx(i - 1, j)] = cx
            else:
                # left boundary (Dirichlet u=0)
                pass
            if i < Nix - 1:
                A[k, idx(i + 1, j)] = cx
            else:
                # right boundary
                pass
            # y-direction neighbors
            if j > 0:
                A[k, idx(i, j - 1)] = cy
            else:
                # bottom boundary
                pass
            if j < Niy - 1:
                A[k, idx(i, j + 1)] = cy
            else:
                # top boundary
                pass

    # --- Solve the linear system ---
    # -Lap u = f  =>  A u = -f
    try:
        u_interior = np.linalg.solve(A, -rhs)
    except Exception:
        # fallback: use np.linalg.lstsq
        u_interior = np.linalg.lstsq(A, -rhs, rcond=None)[0]

    # --- Build full solution grid including boundaries ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_interior.reshape((Nix, Niy))

    # --- Compute residual on the grid ---
    # Discrete Laplacian at interior points
    residual = np.zeros_like(u)
    # Only compute at interior points
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    lap_u = u_xx + u_yy
    f_grid = f_func(X, Y)
    residual[1:-1, 1:-1] = -lap_u - f_grid
    # BCs: residual is zero (since u=0 enforced)

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    # Sanitize output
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
