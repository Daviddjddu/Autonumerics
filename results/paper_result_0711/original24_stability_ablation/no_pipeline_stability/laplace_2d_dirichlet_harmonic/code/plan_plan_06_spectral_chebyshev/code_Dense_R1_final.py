import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Chebyshev points and differentiation matrix
    def chebyshev_points_and_D(N, a, b):
        # Chebyshev points in [-1,1]
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        # Map to [a,b]
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        # Differentiation matrix (Trefethen, Spectral Methods in MATLAB)
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1)).T
        dX = X - X.T + np.eye(N)
        D = (c[:, None] / c[None, :]) / dX
        D = D - np.diag(np.sum(D, axis=1))
        # Scale for [a,b]
        D = 2.0 / (b - a) * D
        return x, D

    # Extract domain and grid size
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 40)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 40)
    # Chebyshev collocation points and D matrices
    x, Dx = chebyshev_points_and_D(Nx, x_min, x_max)
    y, Dy = chebyshev_points_and_D(Ny, y_min, y_max)
    # 2D meshgrid for boundary condition evaluation
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Prepare boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Helper: evaluate BC expression safely
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            return np.zeros_like(x if x is not None else y)
    # Build boundary mask and values
    u = np.zeros((Nx, Ny), dtype=float)
    # x boundaries: i=0 (x=x_min), i=Nx-1 (x=x_max)
    if "u(0,y)" in bc_vals:
        u[0, :] = eval_bc(bc_vals["u(0,y)"], x=x[0], y=y)
    if "u(1,y)" in bc_vals:
        u[-1, :] = eval_bc(bc_vals["u(1,y)"], x=x[-1], y=y)
    # y boundaries: j=0 (y=y_min), j=Ny-1 (y=y_max)
    if "u(x,0)" in bc_vals:
        u[:, 0] = eval_bc(bc_vals["u(x,0)"], x=x, y=y[0])
    if "u(x,1)" in bc_vals:
        u[:, -1] = eval_bc(bc_vals["u(x,1)"], x=x, y=y[-1])
    # Identify interior points (not on boundary)
    interior = np.ones((Nx, Ny), dtype=bool)
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False
    # Flatten interior indices for linear system
    idx_interior = np.argwhere(interior)
    N_interior = idx_interior.shape[0]
    # Build Laplacian operator at interior points
    # For 2D: L = kron(Iy, D2x) + kron(D2y, Ix)
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # We'll assemble the system for u_interior as a vector
    # Map (i,j) -> k for interior points
    ij_to_k = -np.ones((Nx, Ny), dtype=int)
    for k, (i, j) in enumerate(idx_interior):
        ij_to_k[i, j] = k
    # Build system matrix A and RHS b
    A = np.zeros((N_interior, N_interior), dtype=float)
    b = np.zeros(N_interior, dtype=float)
    for row, (i, j) in enumerate(idx_interior):
        # Laplacian at (i,j): sum over x and y directions
        # u_xx: sum_k D2x[i,k] * u[k,j]
        for k in range(Nx):
            if interior[k, j]:
                col = ij_to_k[k, j]
                A[row, col] += D2x[i, k]
            else:
                b[row] -= D2x[i, k] * u[k, j]
        # u_yy: sum_k D2y[j,k] * u[i,k]
        for k in range(Ny):
            if interior[i, k]:
                col = ij_to_k[i, k]
                A[row, col] += D2y[j, k]
            else:
                b[row] -= D2y[j, k] * u[i, k]
    # Solve the linear system
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # fallback: zeros
        u_interior = np.zeros_like(b)
    # Fill in the solution
    for idx, (i, j) in enumerate(idx_interior):
        u[i, j] = u_interior[idx]
    # Compute residual at all points
    # For boundary points, residual is zero (since Dirichlet BC is enforced)
    residual = np.zeros_like(u)
    # For interior points, compute discrete Laplacian
    for idx, (i, j) in enumerate(idx_interior):
        u_xx = np.dot(D2x[i, :], u[:, j])
        u_yy = np.dot(D2y[j, :], u[i, :])
        residual[i, j] = u_xx + u_yy
    # Prepare output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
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
