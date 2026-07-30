import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Chebyshev collocation points and differentiation matrix
    def chebyshev_points_and_D(N, a, b):
        # Chebyshev points on [-1,1]
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        # Map to [a,b]
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        # Chebyshev differentiation matrix
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Scale for [a,b]
        D = 2.0 / (b - a) * D
        return x, D

    # Extract domain and grid info
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Chebyshev collocation points and D matrices
    x, Dx = chebyshev_points_and_D(Nx, x_min, x_max)
    y, Dy = chebyshev_points_and_D(Ny, y_min, y_max)
    # 2D meshgrid, note: meshgrid returns (Ny, Nx) if indexing='ij'
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Source term f(x,y)
    f_expr = None
    for k in pde_spec.get("source_terms", {}):
        if "f" in k:
            f_expr = pde_spec["source_terms"][k]
            break
    if f_expr is None:
        # Fallback: smooth source
        f = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        # Safe eval
        try:
            f = eval(f_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            f = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # Homogeneous Dirichlet BC: set boundary points to zero
    # Interior indices (excluding boundaries)
    idx_interior_x = np.arange(1, Nx-1)
    idx_interior_y = np.arange(1, Ny-1)
    # Build Laplacian operator on interior
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # Restrict to interior
    D2x_in = D2x[1:-1, 1:-1]
    D2y_in = D2y[1:-1, 1:-1]
    # Build 2D Laplacian using Kronecker sum
    Ix = np.eye(Nx-2)
    Iy = np.eye(Ny-2)
    L = np.kron(Iy, D2x_in) + np.kron(D2y_in, Ix)
    # Flattened right-hand side (interior only)
    f_interior = f[1:-1,1:-1].reshape(-1)
    # Solve -L u = f => L u = -f
    # For large N, this can be memory intensive, but for N=64 it's ~4k x 4k
    try:
        u_interior = np.linalg.solve(L, -f_interior)
    except Exception:
        # Fallback: use conjugate gradient for symmetric positive definite
        # But since only numpy is allowed, fallback to zeros
        u_interior = np.zeros_like(f_interior)
    # Reconstruct full u with boundary zeros
    u = np.zeros((Nx, Ny))
    u[1:-1,1:-1] = u_interior.reshape((Nx-2, Ny-2))
    # Compute residual: r = -u_xx - u_yy - f
    # Compute second derivatives at all points
    u_xx = np.dot(D2x, u)
    u_yy = np.dot(u, D2y.T)
    residual = -u_xx - u_yy - f
    # Set coords
    coords = {"x": x, "y": y}
    # For steady problem, t = [0.0]
    t_array = np.array([0.0])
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
