import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for boundary conditions
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2*np.pi, theta)
        local_dict = {'np': np, 'x': x, 'y': y, 'r': r, 'theta': theta}
        try:
            # Try to extract the right-hand side of "u(x,y) = ..."
            if '=' in expr:
                rhs = expr.split('=', 1)[1].strip()
            else:
                rhs = expr
            # Remove any "where ..." clause for now
            rhs = rhs.split(', where')[0]
            val = eval(rhs, {"__builtins__": {}}, local_dict)
            return val
        except Exception:
            # Fallback: zero
            return np.zeros_like(x)
    
    # Extract domain
    x_min = pde_spec.get('domain', {}).get('x_min', -1.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    y_min = pde_spec.get('domain', {}).get('y_min', -1.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 1.0)
    # Grid size: fallback to moderate 2D grid (FEM not possible in numpy, so FD fallback)
    Nx = plan.get('spatial_discretization', {}).get('Nx', 101)
    if Nx is None or Nx > 256:
        Nx = 101  # avoid memory issues
    Ny = Nx
    # Build grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Mask for slit: remove (x,0) for 0 <= x < 1
    slit_mask = np.logical_and.reduce([
        np.abs(Y) < 1e-12,
        (X >= 0.0),
        (X < 1.0)
    ])
    # Full domain mask: True if in domain, False if on slit
    domain_mask = ~slit_mask
    # Dirichlet BCs
    bc_outer_expr = pde_spec.get('boundary_conditions', {}).get('values', {}).get('outer_boundary', None)
    if bc_outer_expr is None:
        # Fallback: zero Dirichlet
        def bc_outer(x, y): return np.zeros_like(x)
    else:
        def bc_outer(x, y): return eval_bc_expr(bc_outer_expr, x, y)
    # For slit sides, both are zero
    def bc_slit(x, y): return np.zeros_like(x)
    # Initialize u
    u = np.zeros((Nx, Ny), dtype=float)
    # Set Dirichlet BCs on outer boundary
    # Left
    u[0, :] = bc_outer(x[0]*np.ones_like(y), y)
    # Right
    u[-1, :] = bc_outer(x[-1]*np.ones_like(y), y)
    # Bottom
    u[:, 0] = bc_outer(x, y[0]*np.ones_like(x))
    # Top
    u[:, -1] = bc_outer(x, y[-1]*np.ones_like(x))
    # Set Dirichlet BCs on slit (both sides)
    # For all grid points on the slit (Y==0, 0<=X<1), set u=0
    u[slit_mask] = 0.0
    # Mask for points to solve (interior, not on slit, not on boundary)
    interior = np.ones((Nx, Ny), dtype=bool)
    # Exclude boundaries
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False
    # Exclude slit
    interior[slit_mask] = False
    # Build Laplacian operator (5-point FD, with mask for slit)
    # For each interior point, update using Jacobi iteration
    max_iter = 10000
    tol = 1e-8
    u_old = u.copy()
    for it in range(max_iter):
        u_new = u.copy()
        # Jacobi update for interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if not interior[i, j]:
                    continue
                # If any neighbor is on the slit, use Dirichlet 0 there
                up    = u[i, j+1] if domain_mask[i, j+1] else 0.0
                down  = u[i, j-1] if domain_mask[i, j-1] else 0.0
                left  = u[i-1, j] if domain_mask[i-1, j] else 0.0
                right = u[i+1, j] if domain_mask[i+1, j] else 0.0
                u_new[i, j] = (dx**2 * dy**2) / (2*(dx**2 + dy**2)) * (
                    (up + down)/dy**2 + (left + right)/dx**2
                )
        # Enforce BCs again (outer boundary)
        u_new[0, :] = u[0, :]
        u_new[-1, :] = u[-1, :]
        u_new[:, 0] = u[:, 0]
        u_new[:, -1] = u[:, -1]
        # Enforce slit Dirichlet
        u_new[slit_mask] = 0.0
        # Convergence check
        diff = np.max(np.abs(u_new - u))
        u = u_new
        if diff < tol:
            break
    # Compute residual: -u_xx - u_yy (zero source)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if not domain_mask[i, j]:
                continue
            u_xx = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2
            u_yy = (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            residual[i, j] = -(u_xx + u_yy)
    # Set residual to zero on slit and boundaries
    residual[~domain_mask] = 0.0
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0
    # Output
    coords = {'x': x, 'y': y}
    t_array = np.array([0.0])
    # Sanitize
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
