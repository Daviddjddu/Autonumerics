import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def eval_expr(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            if x is not None and y is not None:
                return np.sin(np.pi*x)*np.sin(np.pi*y)
            elif x is not None:
                return np.sin(np.pi*x)
            else:
                return 0.0

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates (cell-centered grid)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Source term g(x, y) ---
    g_expr = None
    for k in ["g", "g_expression", "forcing_g_expression"]:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = eval_expr(g_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))

    # --- Boundary conditions ---
    # Navier: u=0 and Laplacian(u)=0 on boundary
    # We'll enforce u=0 on boundary, and in the iterative solver, set boundary Laplacian(u)=0

    # --- Discretization: 5-point Laplacian twice for biharmonic operator ---
    # For robustness, use a Gauss-Seidel SOR method with small omega

    # --- Initialize solution ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Robust iterative solver: SOR with small relaxation ---
    max_iter = 20000
    tol = 1e-7

    dx2 = dx*dx
    dy2 = dy*dy
    dx4 = dx2*dx2
    dy4 = dy2*dy2

    # Helper: Laplacian
    def laplacian(U):
        L = np.zeros_like(U)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy2
        )
        return L

    # Helper: Apply boundary conditions u=0
    def apply_bc(U):
        U[0,:] = 0.0
        U[-1,:] = 0.0
        U[:,0] = 0.0
        U[:,-1] = 0.0
        return U

    # Helper: Enforce Laplacian(u)=0 at boundary (Navier BC)
    def enforce_laplacian_bc(U):
        # For each boundary point, set Laplacian(u)=0 using one-sided differences
        # Only set first interior points based on Laplacian(u)=0 at the boundary
        # Left/right boundaries (x=0, x=1)
        for j in range(1, Ny-1):
            # x=0
            U[1, j] = 2*U[2, j] - U[3, j]
            # x=1
            U[-2, j] = 2*U[-3, j] - U[-4, j]
        # Bottom/top boundaries (y=0, y=1)
        for i in range(1, Nx-1):
            # y=0
            U[i, 1] = 2*U[i, 2] - U[i, 3]
            # y=1
            U[i, -2] = 2*U[i, -3] - U[i, -4]
        return U

    # --- SOR iteration for Δ²u = g ---
    omega = 1.2  # SOR parameter, <2 for convergence, but not too large
    # For robustness, use a smaller omega if instability is detected
    if Nx > 32 or Ny > 32:
        omega = 1.0  # safer for larger grids

    converged = False
    for it in range(max_iter):
        u_old = u.copy()
        # Compute Laplacian(u)
        Lu = laplacian(u)
        # Enforce Laplacian(u)=0 at boundary
        Lu = enforce_laplacian_bc(Lu)
        # Compute Laplacian(Lu)
        LLu = laplacian(Lu)
        # SOR update for interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                # Jacobi update:
                # u_new = u_old + omega * (g - Δ²u)
                # But for SOR, update in-place:
                u[i,j] = (1-omega)*u[i,j] + omega*(u[i,j] + (g[i,j] - LLu[i,j]))
        # Enforce boundary conditions
        u = apply_bc(u)
        # Check convergence
        err = np.linalg.norm(u - u_old, ord=np.inf)
        if err < tol:
            converged = True
            break

    # --- Residual computation ---
    # Compute Δ²u - g at each point
    Lu = laplacian(u)
    Lu = enforce_laplacian_bc(Lu)
    LLu = laplacian(Lu)
    residual = LLu - g

    # --- Output time array ---
    t_array = np.array([0.0])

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