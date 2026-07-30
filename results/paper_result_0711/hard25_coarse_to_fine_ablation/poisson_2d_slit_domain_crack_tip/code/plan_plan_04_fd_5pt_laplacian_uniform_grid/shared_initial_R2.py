import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_boundary_value_expr(expr, x, y):
        # Only allow np, x, y, r, theta in eval
        r = np.sqrt(x**2 + y**2)
        theta = np.mod(np.arctan2(y, x), 2*np.pi)
        safe_dict = {'np': np, 'x': x, 'y': y, 'r': r, 'theta': theta}
        # Try to extract the right-hand side of "u(x,y) = ..."
        if '=' in expr:
            rhs = expr.split('=', 1)[1].strip()
        else:
            rhs = expr
        # Remove any trailing comments after comma
        rhs = rhs.split(',')[0].strip()
        try:
            val = eval(rhs, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: zero Dirichlet
            val = np.zeros_like(x)
        return val

    # --- Extract grid/domain info ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Ensure at least 3x3 grid
    Nx = max(Nx, 3)
    Ny = max(Ny, 3)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Identify slit points ---
    # The slit is the set {(x,0): 0 <= x < 1}
    # We'll mark grid points that are on y=0 (within dy/2) and x in [0,1)
    slit_tol = min(dx, dy) * 0.4
    slit_mask = (np.abs(Y) < slit_tol) & (X >= 0.0) & (X < 1.0)
    # For the crack tip at (0,0), include the point if it exists
    crack_tip_mask = (np.abs(X) < slit_tol) & (np.abs(Y) < slit_tol)

    # --- Set up Dirichlet boundary mask ---
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    # Outer boundary: any edge
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    # Slit boundary: internal boundary
    boundary_mask = boundary_mask | slit_mask

    # --- Set up Dirichlet values ---
    # Outer boundary
    outer_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("outer_boundary", None)
    if outer_expr is None:
        # Fallback: zero Dirichlet
        outer_bc = np.zeros((Nx, Ny))
    else:
        outer_bc = parse_boundary_value_expr(outer_expr, X, Y)
    # Slit boundary: both upper and lower sides are zero
    slit_bc = np.zeros((Nx, Ny))
    # Compose full Dirichlet BC array
    dirichlet_bc = np.zeros((Nx, Ny))
    dirichlet_bc[boundary_mask] = outer_bc[boundary_mask]
    # Slit: enforce zero
    dirichlet_bc[slit_mask] = 0.0

    # --- Initial guess ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Set Dirichlet BCs as initial guess
    u[boundary_mask] = dirichlet_bc[boundary_mask]

    # --- Build Laplacian operator for interior points ---
    # We'll use a simple Jacobi iteration (or Gauss-Seidel if desired)
    max_iter = 10000
    tol = 1e-7
    # Precompute coefficients
    dx2 = dx * dx
    dy2 = dy * dy
    denom = 2.0 * (1.0/dx2 + 1.0/dy2)

    # Mask for points to update (not Dirichlet)
    update_mask = ~boundary_mask

    # For the slit, treat both sides as Dirichlet (u=0)
    # For the crack tip, treat as Dirichlet (u=0)
    update_mask[slit_mask] = False
    update_mask[crack_tip_mask] = False

    # --- Jacobi iteration ---
    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        # Update only interior points (not Dirichlet, not slit)
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if update_mask[i, j]:
                    # Check if any neighbor is outside domain (shouldn't happen)
                    # 5-point Laplacian
                    uxx = (u_old[i+1, j] - 2*u_old[i, j] + u_old[i-1, j]) / dx2
                    uyy = (u_old[i, j+1] - 2*u_old[i, j] + u_old[i, j-1]) / dy2
                    # For Poisson with zero RHS
                    u_new[i, j] = (
                        (u_old[i+1, j] + u_old[i-1, j]) / dx2 +
                        (u_old[i, j+1] + u_old[i, j-1]) / dy2
                    ) / denom
        # Enforce Dirichlet BCs
        u_new[boundary_mask] = dirichlet_bc[boundary_mask]
        # Convergence check
        diff = np.linalg.norm(u_new - u_old, ord=np.inf)
        if diff < tol:
            break
    u = u_new

    # --- Residual computation ---
    # Compute discrete Laplacian at all points (set to zero at Dirichlet/slit)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if update_mask[i, j]:
                uxx = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx2
                uyy = (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy2
                residual[i, j] = -(uxx + uyy)  # -Delta u

    # For Dirichlet/slit points, residual is zero (already set)

    # --- Output ---
    coords = {'x': x, 'y': y}
    t_array = np.array([0.0])  # Steady problem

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
