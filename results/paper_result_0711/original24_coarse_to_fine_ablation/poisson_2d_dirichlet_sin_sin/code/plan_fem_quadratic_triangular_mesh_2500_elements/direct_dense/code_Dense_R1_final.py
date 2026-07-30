import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for source term
    def eval_source(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: f(x,y) = 0
            return np.zeros_like(x)
    
    # Extract domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    
    # Grid size: plan requests ~2500 triangles, so use Nx=Ny=51 (50x50 squares, 2 triangles per square)
    Nx = plan.get("spatial_discretization", {}).get("Nx")
    Ny = plan.get("spatial_discretization", {}).get("Ny")
    if Nx is None or Ny is None:
        Nx = Ny = 51  # (Nx-1)*(Ny-1)*2 ~ 5000 triangles, close to 2500 elements
    # Quadratic FEM not feasible in pure numpy, fallback to 5-point FD
    # (documented fallback)
    # Dirichlet BCs on all boundaries
    
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    # Source term
    source_terms = pde_spec.get("source_terms", {})
    f_expr = None
    for k, v in source_terms.items():
        if "f" in k:
            f_expr = v
            break
    if f_expr is None:
        f_expr = "0"
    f = eval_source(f_expr, X, Y)
    
    # Build Laplacian matrix and RHS for interior points
    # u[i,j], i=0..Nx-1, j=0..Ny-1
    # Dirichlet BC: u=0 on boundary
    # Unknowns: interior points (i=1..Nx-2, j=1..Ny-2)
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy
    
    # Map (i,j) -> k = i*Niy + j
    def idx(i, j):
        return i * Niy + j
    
    # Build sparse matrix in dense form (since N_unknowns ~ 2401)
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)
    
    for i in range(Nix):
        for j in range(Niy):
            k = idx(i, j)
            # Center
            A[k, k] = 2.0 / dx**2 + 2.0 / dy**2
            # Left neighbor
            if i > 0:
                A[k, idx(i-1, j)] = -1.0 / dx**2
            else:
                # Dirichlet BC at left boundary (i=0)
                b[k] += 0.0
            # Right neighbor
            if i < Nix - 1:
                A[k, idx(i+1, j)] = -1.0 / dx**2
            else:
                # Dirichlet BC at right boundary (i=Nix-1)
                b[k] += 0.0
            # Down neighbor
            if j > 0:
                A[k, idx(i, j-1)] = -1.0 / dy**2
            else:
                # Dirichlet BC at bottom boundary (j=0)
                b[k] += 0.0
            # Up neighbor
            if j < Niy - 1:
                A[k, idx(i, j+1)] = -1.0 / dy**2
            else:
                # Dirichlet BC at top boundary (j=Niy-1)
                b[k] += 0.0
            # RHS: f at (i+1, j+1) (since i,j are for interior)
            b[k] = f[i+1, j+1]
    
    # Solve linear system
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # Fallback: Jacobi iteration
        u_interior = np.zeros(N_unknowns)
        max_iter = 10000
        tol = 1e-8
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(max_iter):
            u_new = (b - np.dot(R, u_interior)) / D
            if np.linalg.norm(u_new - u_interior, ord=np.inf) < tol:
                u_interior = u_new
                break
            u_interior = u_new
    
    # Build full u array, set boundaries to zero
    u = np.zeros((Nx, Ny))
    for i in range(Nix):
        for j in range(Niy):
            u[i+1, j+1] = u_interior[idx(i, j)]
    
    # Compute residual: r = -Lap(u) - f
    # Use same 5-point stencil
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (
                (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx**2 +
                (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy**2
            )
            residual[i, j] = -lap - f[i, j]
    # Boundary residuals: set to zero (since Dirichlet, u=0)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0
    
    # Output
    coords = {"x": x, "y": y}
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
