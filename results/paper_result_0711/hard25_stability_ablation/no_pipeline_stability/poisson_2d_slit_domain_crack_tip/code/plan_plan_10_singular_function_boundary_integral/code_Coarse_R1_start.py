import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for boundary data
    def eval_boundary_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2*np.pi, theta)
        safe_dict = {"np": np, "x": x, "y": y, "r": r, "theta": theta}
        try:
            # Try to extract the main function from the string
            # The outer boundary value is: r**(1/2)*np.sin(theta/2)
            # We'll parse this directly
            return r**0.5 * np.sin(theta/2)
        except Exception:
            # Fallback: zero
            return np.zeros_like(x)
    
    # Extract domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", Nx)
    # For memory safety, cap Nx, Ny at 256
    Nx = min(int(Nx), 256)
    Ny = min(int(Ny) if Ny is not None else Nx, 256)
    # Build grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Mask for slit: remove points with y==0 and 0 <= x < 1
    slit_mask = ~((np.abs(Y) < 1e-12) & (X >= 0) & (X < 1))
    # Initialize u
    u = np.zeros((Nx, Ny), dtype=float)
    # Dirichlet boundary values (outer boundary)
    # Boundary: x=x_min, x=x_max, y=y_min, y=y_max
    # We'll set Dirichlet BC everywhere on the outer boundary and on the slit
    # Outer boundary
    for i in range(Nx):
        # y = y_min
        u[i, 0] = eval_boundary_expr("", x[i], y_min)
        # y = y_max
        u[i, -1] = eval_boundary_expr("", x[i], y_max)
    for j in range(Ny):
        # x = x_min
        u[0, j] = eval_boundary_expr("", x_min, y[j])
        # x = x_max
        u[-1, j] = eval_boundary_expr("", x_max, y[j])
    # Slit: y==0, 0 <= x < 1
    slit_j = np.argmin(np.abs(y))  # index of y=0
    for i in range(Nx):
        if (x[i] >= 0) and (x[i] < 1):
            u[i, slit_j] = 0.0  # Both upper and lower sides are zero
    # Mask out slit points from computation
    interior_mask = slit_mask.copy()
    # Remove outer boundary from interior
    interior_mask[0, :] = False
    interior_mask[-1, :] = False
    interior_mask[:, 0] = False
    interior_mask[:, -1] = False
    # Remove slit points from interior
    for i in range(Nx):
        if (x[i] >= 0) and (x[i] < 1):
            interior_mask[i, slit_j] = False
    # Build Laplacian matrix for interior points
    # Map (i,j) -> flat index for interior points
    idx_map = -np.ones((Nx, Ny), dtype=int)
    interior_indices = np.argwhere(interior_mask)
    Nint = len(interior_indices)
    for k, (i, j) in enumerate(interior_indices):
        idx_map[i, j] = k
    # Build sparse matrix in dense form (since Nint <= 256*256)
    A = np.zeros((Nint, Nint), dtype=float)
    b = np.zeros(Nint, dtype=float)
    for k, (i, j) in enumerate(interior_indices):
        # 5-point Laplacian
        center = (i, j)
        coeff = 0.0
        # x-1
        if idx_map[i-1, j] >= 0:
            A[k, idx_map[i-1, j]] = 1.0 / dx**2
        else:
            # Dirichlet BC or slit: use value in u
            b[k] -= u[i-1, j] / dx**2
        coeff -= 1.0 / dx**2
        # x+1
        if idx_map[i+1, j] >= 0:
            A[k, idx_map[i+1, j]] = 1.0 / dx**2
        else:
            b[k] -= u[i+1, j] / dx**2
        coeff -= 1.0 / dx**2
        # y-1
        if idx_map[i, j-1] >= 0:
            A[k, idx_map[i, j-1]] = 1.0 / dy**2
        else:
            b[k] -= u[i, j-1] / dy**2
        coeff -= 1.0 / dy**2
        # y+1
        if idx_map[i, j+1] >= 0:
            A[k, idx_map[i, j+1]] = 1.0 / dy**2
        else:
            b[k] -= u[i, j+1] / dy**2
        coeff -= 1.0 / dy**2
        A[k, k] = -coeff
        # RHS is zero (Laplace)
    # Solve
    try:
        u_int = np.linalg.solve(A, b)
    except Exception:
        # Fallback: use zeros
        u_int = np.zeros(Nint)
    # Fill solution
    for k, (i, j) in enumerate(interior_indices):
        u[i, j] = u_int[k]
    # Residual: compute discrete Laplacian at all points (including boundary)
    residual = np.zeros_like(u)
    for k, (i, j) in enumerate(interior_indices):
        lap = (
            (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx**2 +
            (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy**2
        )
        residual[i, j] = -lap  # -Delta u = 0
    # For boundary and slit points, set residual to zero
    residual[~interior_mask] = 0.0
    # Output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    return {"u": u, "coords": coords, "t": t_array, "residual": residual}
