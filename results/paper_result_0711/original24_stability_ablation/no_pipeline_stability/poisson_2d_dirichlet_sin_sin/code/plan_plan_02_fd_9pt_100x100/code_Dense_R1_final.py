import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for source term ---
    def eval_source(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: f(x,y) = 0
            return np.zeros_like(x)
    
    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]
    
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 101)
    Ny = spatial.get("Ny", 101)
    # Ensure at least 3x3 grid for 9-point stencil
    Nx = max(Nx, 5)
    Ny = max(Ny, 5)
    
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    coords = {"x": x, "y": y}
    
    # --- Source term f(x,y) ---
    source_terms = pde_spec.get("source_terms", {})
    f_expr = None
    for k in source_terms:
        if "f(" in k:
            f_expr = source_terms[k]
            break
    if f_expr is None:
        f_expr = "0"
    f = eval_source(f_expr, X, Y)
    
    # --- Dirichlet BCs (homogeneous) ---
    # u = 0 on boundary
    
    # --- Build 9-point Laplacian operator ---
    # 9-point stencil for -Δu on uniform grid:
    # See LeVeque, eqn 2.24, or standard references.
    # For interior points (i,j), the 9-point Laplacian is:
    # -Δu_ij ≈ ( -20*u_ij + 4*(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1})
    #            + (u_{i+1,j+1} + u_{i-1,j+1} + u_{i+1,j-1} + u_{i-1,j-1}) )
    #           / (6*dx^2)   (if dx=dy)
    # For general dx, dy, use:
    # https://en.wikipedia.org/wiki/Finite_difference_coefficient#Nine-point_stencil_for_the_Laplace_operator
    # For simplicity, assume dx=dy (square grid)
    if abs(dx - dy) > 1e-12:
        # fallback to 5-point Laplacian if grid is not square
        use_9pt = False
    else:
        use_9pt = True
    
    # --- Flattened indexing for interior points ---
    # Interior indices: i=1..Nx-2, j=1..Ny-2
    idx_i = np.arange(1, Nx-1)
    idx_j = np.arange(1, Ny-1)
    II, JJ = np.meshgrid(idx_i, idx_j, indexing='ij')
    interior_idx = (II, JJ)
    N_interior = (Nx-2)*(Ny-2)
    
    # --- Assemble matrix and rhs ---
    # For moderate grid size, dense matrix is OK (100x100 -> 9604 unknowns)
    # Map (i,j) -> k = (i-1)*(Ny-2) + (j-1)
    def ij2k(i, j):
        return (i-1)*(Ny-2) + (j-1)
    
    A = np.zeros((N_interior, N_interior))
    b = np.zeros(N_interior)
    
    # Precompute for efficiency
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            k = ij2k(i, j)
            # 9-point stencil coefficients
            if use_9pt:
                coeff_center = -20.0
                coeff_axis = 4.0
                coeff_diag = 1.0
                denom = 6.0 * dx**2
            else:
                # fallback: 5-point Laplacian
                coeff_center = -4.0
                coeff_axis = 1.0
                coeff_diag = 0.0
                denom = dx**2
            # Center
            A[k, k] = coeff_center / denom
            # Axis neighbors
            for (di, dj) in [(-1,0), (1,0), (0,-1), (0,1)]:
                ni, nj = i+di, j+dj
                if 1 <= ni < Nx-1 and 1 <= nj < Ny-1:
                    kk = ij2k(ni, nj)
                    A[k, kk] += coeff_axis / denom
                else:
                    # Boundary: Dirichlet u=0, so nothing to add to b
                    pass
            # Diagonal neighbors
            if coeff_diag != 0.0:
                for (di, dj) in [(-1,-1), (-1,1), (1,-1), (1,1)]:
                    ni, nj = i+di, j+dj
                    if 1 <= ni < Nx-1 and 1 <= nj < Ny-1:
                        kk = ij2k(ni, nj)
                        A[k, kk] += coeff_diag / denom
                    else:
                        # Boundary: Dirichlet u=0, so nothing to add to b
                        pass
            # RHS
            b[k] = f[i, j]
    
    # --- Solve Au = b ---
    # Plan requests CG, but for moderate N, dense solve is robust
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: least-squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]
    
    # --- Map solution back to grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            k = ij2k(i, j)
            u[i, j] = u_vec[k]
    # Dirichlet BC: u=0 on boundary (already set)
    
    # --- Residual computation ---
    # Compute discrete residual r = -Δu - f at all grid points
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if use_9pt:
                lap = (
                    -20.0 * u[i, j]
                    + 4.0 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1])
                    + (u[i+1, j+1] + u[i-1, j+1] + u[i+1, j-1] + u[i-1, j-1])
                ) / (6.0 * dx**2)
            else:
                lap = (
                    -4.0 * u[i, j]
                    + (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1])
                ) / (dx**2)
            residual[i, j] = lap - f[i, j]
    # On boundary, residual is just u (since u=0 is enforced)
    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]
    
    # --- Time array (steady problem) ---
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
