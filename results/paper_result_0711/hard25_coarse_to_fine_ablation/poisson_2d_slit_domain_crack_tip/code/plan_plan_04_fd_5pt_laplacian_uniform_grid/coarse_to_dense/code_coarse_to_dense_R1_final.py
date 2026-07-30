import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_boundary_value_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.mod(np.arctan2(y, x), 2 * np.pi)
        safe_dict = {'np': np, 'x': x, 'y': y, 'r': r, 'theta': theta}
        # Try to extract the main formula from the string
        # e.g., "u(x,y) = r**0.5 * np.sin(theta/2), where ..."
        if '=' in expr:
            expr = expr.split('=')[1]
        if ',' in expr:
            expr = expr.split(',')[0]
        expr = expr.strip()
        try:
            val = eval(expr, {"__builtins__": None}, safe_dict)
        except Exception:
            # Fallback: zero Dirichlet
            val = np.zeros_like(x)
        return val

    # --- Domain and grid setup ---
    # Bounds
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    # Ensure at least 3 points in each direction
    Nx = max(Nx, 3)
    Ny = max(Ny, 3)
    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Mask for slit domain ---
    # The slit is the segment {(x,0): 0 <= x < 1}
    # Remove grid points where y==0 (within tolerance), x in [0,1)
    slit_tol = 1e-12
    slit_mask = np.zeros_like(X, dtype=bool)
    # Find indices where y is closest to 0
    y0_idx = np.argmin(np.abs(y))
    y0_val = y[y0_idx]
    # For all x in [0,1), at y==0, mask out
    for i in range(Nx):
        if 0.0 <= x[i] < 1.0:
            slit_mask[i, y0_idx] = True
    # The domain mask: True = inside domain, False = outside (slit)
    domain_mask = ~slit_mask

    # --- Initialize u ---
    u = np.zeros((Nx, Ny), dtype=float)
    # --- Dirichlet boundary conditions ---
    # Outer boundary: all edges
    bc_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("outer_boundary", None)
    if bc_expr is None:
        # Fallback: zero Dirichlet
        bc_expr = "0.0"
    # Set boundary on all four sides
    # Left (x = x_min)
    u[0, :] = parse_boundary_value_expr(bc_expr, x[0], y)
    # Right (x = x_max)
    u[-1, :] = parse_boundary_value_expr(bc_expr, x[-1], y)
    # Bottom (y = y_min)
    u[:, 0] = parse_boundary_value_expr(bc_expr, x, y[0])
    # Top (y = y_max)
    u[:, -1] = parse_boundary_value_expr(bc_expr, x, y[-1])

    # --- Slit boundary Dirichlet: both sides of slit are zero ---
    # For y==0, x in [0,1), set u=0 (already zero by init, but enforce)
    for i in range(Nx):
        if 0.0 <= x[i] < 1.0:
            u[i, y0_idx] = 0.0

    # --- Mask out slit points ---
    u[~domain_mask] = 0.0  # Not used, but for safety

    # --- Build Laplacian operator (5-point FD) ---
    # We'll use a simple Jacobi iteration for Laplace's equation
    max_iter = 10000
    tol = 1e-8
    # Precompute coefficients
    dx2 = dx * dx
    dy2 = dy * dy
    denom = 2.0 * (1.0/dx2 + 1.0/dy2)
    # Mask for interior points (excluding boundaries and slit)
    interior = np.ones_like(u, dtype=bool)
    # Exclude boundaries
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False
    # Exclude slit
    interior[~domain_mask] = False

    # --- Jacobi iteration ---
    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        # Jacobi update only for interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if not interior[i, j]:
                    continue
                # If any neighbor is slit, use Dirichlet 0 for that neighbor
                u_ip1 = u_old[i+1, j] if domain_mask[i+1, j] else 0.0
                u_im1 = u_old[i-1, j] if domain_mask[i-1, j] else 0.0
                u_jp1 = u_old[i, j+1] if domain_mask[i, j+1] else 0.0
                u_jm1 = u_old[i, j-1] if domain_mask[i, j-1] else 0.0
                u_new[i, j] = ((u_ip1 + u_im1)/dx2 + (u_jp1 + u_jm1)/dy2) / denom
        # Enforce Dirichlet BCs after update
        # Outer boundaries
        u_new[0, :] = u[0, :]
        u_new[-1, :] = u[-1, :]
        u_new[:, 0] = u[:, 0]
        u_new[:, -1] = u[:, -1]
        # Slit
        for i in range(Nx):
            if 0.0 <= x[i] < 1.0:
                u_new[i, y0_idx] = 0.0
        # Mask out slit points
        u_new[~domain_mask] = 0.0
        # Check convergence (max change in interior)
        diff = np.abs(u_new - u_old)
        max_diff = np.max(diff[interior])
        if max_diff < tol:
            break
    u = u_new

    # --- Residual computation ---
    # Discrete Laplacian at each interior point
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if not interior[i, j]:
                continue
            u_ip1 = u[i+1, j] if domain_mask[i+1, j] else 0.0
            u_im1 = u[i-1, j] if domain_mask[i-1, j] else 0.0
            u_jp1 = u[i, j+1] if domain_mask[i, j+1] else 0.0
            u_jm1 = u[i, j-1] if domain_mask[i, j-1] else 0.0
            lap = (u_ip1 - 2*u[i, j] + u_im1)/dx2 + (u_jp1 - 2*u[i, j] + u_jm1)/dy2
            residual[i, j] = -lap  # -Delta u = 0

    # For points outside the domain (slit), set residual to 0
    residual[~domain_mask] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
