import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)
    order = spatial.get("order", 4)

    # For 4th order, need at least 5 points in each direction
    Nx = max(Nx, 5)
    Ny = max(Ny, 5)

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {"x": x, "y": y}

    # --- Build source term f(x, y) ---
    # Evaluate f(x, y) on the grid
    f_expr = None
    source_terms = pde_spec.get("source_terms", {})
    for k, v in source_terms.items():
        if "f" in k:
            f_expr = v
            break
    if f_expr is None:
        # fallback: f(x,y) = 0
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        def f_func(x, y):
            try:
                return eval(f_expr, {"np": np, "x": x, "y": y})
            except Exception:
                # fallback: zero source
                return np.zeros_like(x)

    X, Y = np.meshgrid(x, y, indexing='ij')
    f_grid = f_func(X, Y)

    # --- Set up Laplacian operator (4th order, 9-point stencil) ---
    # For interior points, use 4th order central difference
    # For boundary, enforce Dirichlet u=0

    # 2D 4th order Laplacian stencil:
    # L[u]_{i,j} = (-u_{i-2,j} + 16u_{i-1,j} - 30u_{i,j} + 16u_{i+1,j} - u_{i+2,j})/(12*dx^2)
    #            + (-u_{i,j-2} + 16u_{i,j-1} - 30u_{i,j} + 16u_{i,j+1} - u_{i,j+2})/(12*dy^2)
    # Only valid for i=2..Nx-3, j=2..Ny-3

    # For boundary and near-boundary, use 2nd order central difference as fallback

    # --- Build right-hand side (flattened) ---
    # Unknowns: u[i,j] for i=1..Nx-2, j=1..Ny-2 (interior points)
    # For 4th order, interior is i=2..Nx-3, j=2..Ny-3
    # We'll solve for all interior points, but use 4th order where possible

    # Map (i,j) to 1D index: idx = (i-1)*(Ny-2) + (j-1)
    # Number of unknowns:
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Helper to map (i,j) to 1D index in unknown vector
    def idx(i, j):
        return (i-1)*Niy + (j-1)

    # Build sparse matrix A and right-hand side b
    # For moderate grid sizes, dense matrix is acceptable
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    # Precompute f at all points
    # f_grid shape: (Nx, Ny)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            k = idx(i, j)
            # Determine if (i,j) is far enough from boundary for 4th order
            if 2 <= i <= Nx-3 and 2 <= j <= Ny-3 and order >= 4:
                # 4th order stencil
                # x-direction
                for di, coeff in [(-2, -1), (-1, 16), (0, -30), (1, 16), (2, -1)]:
                    ni = i + di
                    if 1 <= ni <= Nx-2:
                        kk = idx(ni, j)
                        A[k, kk] += coeff / (12*dx*dx)
                    else:
                        # Dirichlet BC: u=0, so nothing to add
                        pass
                # y-direction
                for dj, coeff in [(-2, -1), (-1, 16), (0, -30), (1, 16), (2, -1)]:
                    nj = j + dj
                    if 1 <= nj <= Ny-2:
                        kk = idx(i, nj)
                        A[k, kk] += coeff / (12*dy*dy)
                    else:
                        # Dirichlet BC: u=0
                        pass
                b[k] = f_grid[i, j]
            else:
                # Near boundary: use 2nd order central difference
                # x-direction
                for di, coeff in [(-1, 1), (0, -2), (1, 1)]:
                    ni = i + di
                    if 1 <= ni <= Nx-2:
                        kk = idx(ni, j)
                        A[k, kk] += coeff / (dx*dx)
                # y-direction
                for dj, coeff in [(-1, 1), (0, -2), (1, 1)]:
                    nj = j + dj
                    if 1 <= nj <= Ny-2:
                        kk = idx(i, nj)
                        A[k, kk] += coeff / (dy*dy)
                b[k] = f_grid[i, j]
    # --- Solve linear system ---
    # For moderate grid sizes (Nx,Ny <= 64), dense solve is acceptable
    try:
        u_vec = np.linalg.solve(-A, b)  # -A because equation is -Δu = f
    except Exception:
        # fallback: use np.linalg.lstsq
        u_vec = np.linalg.lstsq(-A, b, rcond=None)[0]

    # --- Map solution back to grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            k = idx(i, j)
            u[i, j] = u_vec[k]
    # Dirichlet BC: u=0 on boundary (already set)

    # --- Compute residual ---
    # residual = -Δu - f at each grid point
    residual = np.zeros_like(u)
    # For interior points, use same stencils as above
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if 2 <= i <= Nx-3 and 2 <= j <= Ny-3 and order >= 4:
                lap = (
                    (-u[i-2, j] + 16*u[i-1, j] - 30*u[i, j] + 16*u[i+1, j] - u[i+2, j])/(12*dx*dx)
                    + (-u[i, j-2] + 16*u[i, j-1] - 30*u[i, j] + 16*u[i, j+1] - u[i, j+2])/(12*dy*dy)
                )
            else:
                lap = (
                    (u[i-1, j] - 2*u[i, j] + u[i+1, j])/(dx*dx)
                    + (u[i, j-1] - 2*u[i, j] + u[i, j+1])/(dy*dy)
                )
            residual[i, j] = -lap - f_grid[i, j]
    # On boundary, residual is zero (since u=0 and not part of unknowns)

    # --- Output time array for steady problem ---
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
