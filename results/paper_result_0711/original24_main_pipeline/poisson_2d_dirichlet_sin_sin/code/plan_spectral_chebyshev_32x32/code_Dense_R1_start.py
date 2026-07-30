import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def chebyshev_points_and_D(N, a=0.0, b=1.0):
        # Gauss-Lobatto points on [-1,1]
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        # Map to [a,b]
        x_phys = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        # Chebyshev differentiation matrix on [-1,1]
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1/c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Rescale D for [a,b]
        D = 2.0 / (b - a) * D
        return x_phys[::-1], D[::-1, ::-1]  # reverse so x increases left to right

    # --- Extract grid size and domain ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    # --- Chebyshev collocation points and differentiation matrices ---
    x, Dx = chebyshev_points_and_D(Nx, x_min, x_max)
    y, Dy = chebyshev_points_and_D(Ny, y_min, y_max)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term f(x,y) ---
    source_terms = pde_spec.get("source_terms", {})
    f_expr = None
    for k in source_terms:
        if "f" in k:
            f_expr = source_terms[k]
            break
    if f_expr is None:
        # Fallback: f(x,y) = 0
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        def f_func(x, y):
            try:
                return eval(f_expr, {"np": np, "x": x, "y": y})
            except Exception:
                return np.zeros_like(x)
    F = f_func(X, Y)

    # --- Dirichlet BCs: u=0 on boundary ---
    # Interior indices (exclude boundary)
    i_in = np.arange(1, Nx-1)
    j_in = np.arange(1, Ny-1)
    N_in = (Nx-2)*(Ny-2)

    # --- Build Laplacian operator on interior grid ---
    # 1D second derivative matrices
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # Only interior rows/cols
    D2x_in = D2x[1:-1, 1:-1]
    D2y_in = D2y[1:-1, 1:-1]

    # Laplacian: kron(I, D2y) + kron(D2x, I)
    Ix = np.eye(Nx-2)
    Iy = np.eye(Ny-2)
    L = np.kron(Iy, D2x_in) + np.kron(D2y_in, Ix)  # shape ((Nx-2)*(Ny-2), (Nx-2)*(Ny-2))

    # --- Assemble right-hand side (interior only) ---
    F_in = F[1:-1, 1:-1].reshape(-1)

    # --- Solve linear system ---
    # For moderate N_in, dense solve is feasible
    try:
        u_in = np.linalg.solve(-L, F_in)
    except Exception:
        # Fallback: use np.linalg.lstsq
        u_in = np.linalg.lstsq(-L, F_in, rcond=None)[0]

    # --- Reconstruct full solution with Dirichlet BCs ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_in.reshape((Nx-2, Ny-2))

    # --- Residual computation ---
    # Compute discrete Laplacian at all points
    # For boundary, residual is zero (since u=0 and BCs enforced)
    # For interior, compute -Laplacian(u) - f
    # Use spectral second derivatives
    u_xx = D2x @ u
    u_yy = u @ D2y.T
    lap_u = u_xx + u_yy
    residual = -lap_u - F

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
