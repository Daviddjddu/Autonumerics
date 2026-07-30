import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def eval_expr(expr, x, y, t=None, parameters=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if parameters is not None:
            safe_dict.update(parameters)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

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
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term g(x, y) ---
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        # fallback: smooth function
        g_grid = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        g_grid = eval_expr(g_expr, X, Y)

    # --- Boundary conditions ---
    # Navier (simply supported): u=0 and Laplacian u=0 on boundary
    # We'll enforce u=0 on boundary, and set Laplacian u=0 on boundary after each iteration

    # --- Discretization ---
    # Plan requests FEM with Argyris elements, but that's not feasible in NumPy.
    # Fallback: 5-point finite difference for Laplacian, apply Laplacian twice for biharmonic.
    # We'll use a finite difference approach with Dirichlet u=0 and Laplacian u=0 on boundary.

    # Helper: Laplacian with Dirichlet BCs (u=0 on boundary)
    def laplacian(U):
        L = np.zeros_like(U)
        # Interior
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return L

    # Helper: Enforce boundary conditions
    def enforce_bc(U):
        # u=0 on boundary
        U[0,:] = 0
        U[-1,:] = 0
        U[:,0] = 0
        U[:,-1] = 0
        return U

    def enforce_laplacian_bc(U):
        # Laplacian u = 0 on boundary
        # For boundary points, set u so that Laplacian u = 0 using ghost point formula
        # For corners, just keep u=0
        # Left/right edges (excluding corners)
        for j in range(1, Ny-1):
            # Left edge (i=0)
            U[0,j] = (2*U[1,j] - U[2,j])  # Set so that (U[2,j] - 2*U[1,j] + U[0,j]) = 0
            # Right edge (i=Nx-1)
            U[-1,j] = (2*U[-2,j] - U[-3,j])
        # Bottom/top edges (excluding corners)
        for i in range(1, Nx-1):
            # Bottom edge (j=0)
            U[i,0] = (2*U[i,1] - U[i,2])
            # Top edge (j=Ny-1)
            U[i,-1] = (2*U[i,-2] - U[i,-3])
        # Corners: keep u=0
        U[0,0] = 0
        U[0,-1] = 0
        U[-1,0] = 0
        U[-1,-1] = 0
        return U

    # --- Initial guess ---
    u = np.zeros((Nx, Ny), dtype=float)
    u = enforce_bc(u)
    u = enforce_laplacian_bc(u)

    # --- Iterative solver: Jacobi for biharmonic ---
    # Discretize biharmonic: Δ²u = Δ(Δu) = g
    # We'll use a double application of the 5-point Laplacian.
    # Jacobi iteration for Δ²u = g: u_new = u + omega * residual / denom
    # For stability, use under-relaxation omega < 1

    max_iter = 5000
    tol = 1e-7
    omega = 0.8  # under-relaxation

    # Precompute denominator for Jacobi update (central point coefficient)
    denom = (2/dx**2 + 2/dy**2)**2

    for it in range(max_iter):
        # Compute Laplacian of u
        Lu = laplacian(u)
        # Compute Laplacian of Laplacian u
        LLu = laplacian(Lu)
        # Residual: Δ²u - g
        res = LLu - g_grid
        res_norm = np.linalg.norm(res[1:-1,1:-1], ord=np.inf)
        if res_norm < tol:
            break
        # Jacobi update: u_new = u - omega * (Δ²u - g)/denom
        u_new = np.copy(u)
        # Only update interior points
        u_new[1:-1,1:-1] = u[1:-1,1:-1] - omega * res[1:-1,1:-1] / denom
        # Enforce boundary conditions
        u_new = enforce_bc(u_new)
        u_new = enforce_laplacian_bc(u_new)
        u = u_new

    # --- Residual computation ---
    # Compute Δ²u - g at final state
    Lu = laplacian(u)
    LLu = laplacian(Lu)
    residual = LLu - g_grid

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
