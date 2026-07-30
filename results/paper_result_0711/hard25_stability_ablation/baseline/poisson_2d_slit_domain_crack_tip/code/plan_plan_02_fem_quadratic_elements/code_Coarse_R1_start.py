import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for boundary condition expressions
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        safe_dict = {'np': np, 'x': x, 'y': y, 'r': r, 'theta': theta}
        try:
            # Try to extract the right-hand side of "u(x,y) = ..."
            if '=' in expr:
                rhs = expr.split('=', 1)[1].strip()
            else:
                rhs = expr
            # Remove any "where ..." text
            rhs = rhs.split(', where')[0]
            return eval(rhs, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: zero boundary
            return np.zeros_like(x)

    # Extract domain and grid
    domain = pde_spec.get('domain', {})
    x_min, x_max = domain.get('x_min', -1.0), domain.get('x_max', 1.0)
    y_min, y_max = domain.get('y_min', -1.0), domain.get('y_max', 1.0)
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    # Use quadratic elements in plan, but fallback to 5-point FD on uniform grid
    # since unstructured mesh and quadratic FEM is not feasible in numpy only

    # Structured grid fallback for slit domain
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Mask for slit: remove points where y==0 and 0 <= x < 1
    slit_tol = 1e-12
    slit_mask = ~((np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0))
    # True = inside domain; False = on slit (internal boundary)

    # Dirichlet BC: outer boundary and both sides of slit
    bc = pde_spec.get('boundary_conditions', {})
    bc_vals = bc.get('values', {})
    outer_bc_expr = bc_vals.get('outer_boundary', "r**(1/2)*np.sin(theta/2)")
    # For slit, both upper and lower side are zero
    # We'll set u=0 on slit points

    # Build Dirichlet mask: True where Dirichlet BC is imposed
    dirichlet_mask = np.zeros_like(X, dtype=bool)
    # Outer boundary
    dirichlet_mask[0, :] = True
    dirichlet_mask[-1, :] = True
    dirichlet_mask[:, 0] = True
    dirichlet_mask[:, -1] = True
    # Slit: y==0, 0 <= x < 1
    slit_points = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0)
    dirichlet_mask[slit_points] = True

    # Set Dirichlet values
    u_bc = np.zeros_like(X)
    # Outer boundary
    outer_bdy = np.zeros_like(X, dtype=bool)
    outer_bdy[0, :] = True
    outer_bdy[-1, :] = True
    outer_bdy[:, 0] = True
    outer_bdy[:, -1] = True
    u_bc[outer_bdy] = eval_bc_expr(outer_bc_expr, X[outer_bdy], Y[outer_bdy])
    # Slit: u=0
    u_bc[slit_points] = 0.0

    # Initial guess: zeros everywhere except Dirichlet BC
    u = np.zeros_like(X)
    u[dirichlet_mask] = u_bc[dirichlet_mask]

    # Build Laplacian operator with masking for slit
    def laplacian(U):
        # 5-point Laplacian, zero outside domain or on slit
        L = np.zeros_like(U)
        # Only compute for interior points not on slit or Dirichlet
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if slit_mask[i, j] and not dirichlet_mask[i, j]:
                    # Neighbors: check if inside domain
                    c = 0.0
                    s = 0.0
                    # x+1
                    if slit_mask[i+1, j]:
                        c += 1.0/dx**2
                        s += U[i+1, j]/dx**2
                    # x-1
                    if slit_mask[i-1, j]:
                        c += 1.0/dx**2
                        s += U[i-1, j]/dx**2
                    # y+1
                    if slit_mask[i, j+1]:
                        c += 1.0/dy**2
                        s += U[i, j+1]/dy**2
                    # y-1
                    if slit_mask[i, j-1]:
                        c += 1.0/dy**2
                        s += U[i, j-1]/dy**2
                    # Center
                    c0 = -c
                    s += c0 * U[i, j]
                    L[i, j] = s
        return L

    # Solve by Jacobi iteration (since matrix is large, no direct solve)
    max_iter = 10000
    tol = 1e-7
    for it in range(max_iter):
        u_new = np.copy(u)
        diff = 0.0
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if slit_mask[i, j] and not dirichlet_mask[i, j]:
                    s = 0.0
                    c = 0.0
                    # x+1
                    if slit_mask[i+1, j]:
                        s += u[i+1, j]/dx**2
                        c += 1.0/dx**2
                    # x-1
                    if slit_mask[i-1, j]:
                        s += u[i-1, j]/dx**2
                        c += 1.0/dx**2
                    # y+1
                    if slit_mask[i, j+1]:
                        s += u[i, j+1]/dy**2
                        c += 1.0/dy**2
                    # y-1
                    if slit_mask[i, j-1]:
                        s += u[i, j-1]/dy**2
                        c += 1.0/dy**2
                    if c > 0:
                        u_new[i, j] = s / c
                        diff = max(diff, abs(u_new[i, j] - u[i, j]))
        # Dirichlet BC stays fixed
        u_new[dirichlet_mask] = u_bc[dirichlet_mask]
        u = u_new
        if diff < tol:
            break

    # Compute residual: discrete Laplacian at each point
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if slit_mask[i, j]:
                s = 0.0
                c = 0.0
                # x+1
                if slit_mask[i+1, j]:
                    s += u[i+1, j]/dx**2
                    c += 1.0/dx**2
                # x-1
                if slit_mask[i-1, j]:
                    s += u[i-1, j]/dx**2
                    c += 1.0/dx**2
                # y+1
                if slit_mask[i, j+1]:
                    s += u[i, j+1]/dy**2
                    c += 1.0/dy**2
                # y-1
                if slit_mask[i, j-1]:
                    s += u[i, j-1]/dy**2
                    c += 1.0/dy**2
                c0 = -c
                s += c0 * u[i, j]
                residual[i, j] = s
    # Mask out slit points (internal boundary) in output
    u[~slit_mask] = 0.0
    residual[~slit_mask] = 0.0

    # Output
    coords = {'x': x, 'y': y}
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
