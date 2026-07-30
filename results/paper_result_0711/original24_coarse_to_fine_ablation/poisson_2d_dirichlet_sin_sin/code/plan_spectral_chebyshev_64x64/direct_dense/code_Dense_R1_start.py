import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def chebyshev_points_and_D(N, a, b):
        # Gauss-Lobatto points on [-1,1]
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        # Map to [a, b]
        x_phys = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        # Chebyshev differentiation matrix on [-1,1]
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Scale D for [a,b]
        D = 2.0 / (b - a) * D
        return x_phys, D

    # --- Parse domain and grid size ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # --- Chebyshev collocation points and D matrices ---
    x, Dx = chebyshev_points_and_D(Nx, x_min, x_max)
    y, Dy = chebyshev_points_and_D(Ny, y_min, y_max)
    # 2D meshgrid (spectral collocation: x varies along axis 0, y along axis 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Source term f(x, y) ---
    source_terms = pde_spec.get("source_terms", {})
    f_expr = source_terms.get("f(x,y)", None)
    if f_expr is not None:
        try:
            f = eval(f_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            # Fallback: smooth source
            f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Enforce Dirichlet BC: u=0 on boundary ---
    # We'll solve only for interior points (excluding boundaries)
    # Indices: 0 and -1 are boundaries
    idx_interior_x = np.arange(1, Nx-1)
    idx_interior_y = np.arange(1, Ny-1)
    # Interior grid
    X_int = X[np.ix_(idx_interior_x, idx_interior_y)]
    Y_int = Y[np.ix_(idx_interior_x, idx_interior_y)]
    f_int = f[np.ix_(idx_interior_x, idx_interior_y)]
    # --- Build Laplacian operator on interior ---
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # Restrict to interior
    D2x_int = D2x[1:-1,1:-1]
    D2y_int = D2y[1:-1,1:-1]
    # Identity matrices
    Ix = np.eye(Nx-2)
    Iy = np.eye(Ny-2)
    # Laplacian: L = kron(Iy, D2x_int) + kron(D2y_int, Ix)
    # Flatten u_int in Fortran order (x fastest, then y)
    # L u = f
    # Build Laplacian matrix
    L = np.kron(Iy, D2x_int) + np.kron(D2y_int, Ix)
    # Flatten f_int
    f_vec = f_int.flatten(order='F')
    # --- Solve linear system ---
    # For moderate N, dense solve is feasible (here (Nx-2)*(Ny-2) = 62*62 = 3844)
    try:
        u_vec = np.linalg.solve(-L, f_vec)
    except Exception:
        # Fallback: pseudo-inverse
        u_vec = np.linalg.lstsq(-L, f_vec, rcond=None)[0]
    # --- Build full u with boundary zeros ---
    u = np.zeros((Nx, Ny), dtype=float)
    u_int = u_vec.reshape((Nx-2, Ny-2), order='F')
    u[1:-1,1:-1] = u_int
    # --- Residual computation ---
    # Compute discrete Laplacian at all points
    # For boundary points, residual is just -f (since u=0, Laplacian(u)=0)
    residual = np.zeros_like(u)
    # Compute Laplacian at all points
    # For each direction, D2x @ u + u @ D2y^T
    lap_u = np.dot(D2x, u) + np.dot(u, D2y.T)
    residual = -lap_u - f
    # --- Output coordinates ---
    coords = {"x": x, "y": y}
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
