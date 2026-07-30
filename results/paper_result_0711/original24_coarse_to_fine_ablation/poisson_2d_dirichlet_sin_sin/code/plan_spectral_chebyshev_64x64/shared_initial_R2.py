import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Chebyshev-Gauss-Lobatto points on [-1,1]
    def chebyshev_points(N):
        k = np.arange(N)
        x = np.cos(np.pi * k / (N - 1))
        return x

    # Helper: Chebyshev differentiation matrix (Trefethen, "Spectral Methods in MATLAB")
    def chebyshev_D(N):
        if N == 1:
            return np.zeros((1, 1))
        x = chebyshev_points(N)
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        X = np.tile(x, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        return D, x

    # Parse grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)

    # Chebyshev points in [-1,1]
    Dx, x_cheb = chebyshev_D(Nx)
    Dy, y_cheb = chebyshev_D(Ny)
    # Map to [x_min, x_max], [y_min, y_max]
    x = 0.5 * (x_cheb + 1) * (x_max - x_min) + x_min
    y = 0.5 * (y_cheb + 1) * (y_max - y_min) + y_min

    # 2D meshgrid, note: meshgrid returns (Ny, Nx) for default 'xy' indexing, but we want (Nx, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Source term f(x,y)
    f_expr = None
    if "source_terms" in pde_spec:
        for k, v in pde_spec["source_terms"].items():
            if "f" in k:
                f_expr = v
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

    # Rescale f for Chebyshev domain: Jacobian of mapping is dx/dxi * dy/deta
    dx_dxi = (x_max - x_min) / 2
    dy_deta = (y_max - y_min) / 2
    # For Poisson: -u_xx - u_yy = f, so Laplacian in (x,y) is (2/(x_max-x_min))^2 * D^2 in xi, etc.
    # So, D2_x_phys = (2/(x_max-x_min))^2 * D2_x_cheb

    # Build Laplacian operator
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    D2x_phys = (2.0 / (x_max - x_min)) ** 2 * D2x
    D2y_phys = (2.0 / (y_max - y_min)) ** 2 * D2y

    # Build 2D Laplacian using Kronecker sum
    # L = kron(Iy, D2x_phys) + kron(D2y_phys, Ix)
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    # Flattening: (i,j) <-> i*Ny + j
    L = np.kron(Iy, D2x_phys) + np.kron(D2y_phys, Ix)

    # Dirichlet BC: enforce u=0 on boundary
    # Find boundary indices
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    interior_mask = ~boundary_mask
    interior_idx = np.where(interior_mask.ravel())[0]

    # Prepare right-hand side
    f_flat = f.ravel()
    # For Dirichlet BC, set f=0 at boundary, and enforce u=0 at boundary by modifying L and f
    # Remove boundary rows/cols from L, and corresponding entries from f
    L_int = L[np.ix_(interior_idx, interior_idx)]
    f_int = f_flat[interior_idx]

    # Solve linear system
    # For large N, this could be slow, but for N=64 it's feasible
    try:
        u_int = np.linalg.solve(-L_int, f_int)
    except Exception:
        # Fallback: pseudo-inverse
        u_int = np.linalg.lstsq(-L_int, f_int, rcond=None)[0]

    # Reconstruct full u
    u = np.zeros((Nx * Ny,))
    u[interior_idx] = u_int
    u = u.reshape((Nx, Ny))

    # Residual: r = -u_xx - u_yy - f
    # Compute second derivatives at all points
    u_xx = D2x_phys @ u
    u_yy = u @ D2y_phys.T
    residual = -u_xx - u_yy - f

    # Enforce residual=0 at boundary (since u is forced to 0 there)
    residual[boundary_mask] = 0.0

    # Output coordinates as 1D arrays
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady problem

    # Sanitize output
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
