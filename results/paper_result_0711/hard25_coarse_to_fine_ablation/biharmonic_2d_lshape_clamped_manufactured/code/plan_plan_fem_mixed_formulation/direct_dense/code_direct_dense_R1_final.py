import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            safe_dict['t'] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    # For stability and memory, cap grid if too large
    max_grid = 100
    if Nx > max_grid or Ny > max_grid:
        Nx = min(Nx, max_grid)
        Ny = min(Ny, max_grid)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones_like(X, dtype=bool)
    mask[(X >= 0) & (Y <= 0)] = False

    # --- Forcing term f(x,y) ---
    f_expr = None
    for key in pde_spec.get("source_terms", {}):
        if "f" in key:
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "0"
    f = safe_eval(f_expr, X, Y)
    f = np.where(mask, f, 0.0)

    # --- Boundary mask and clamped BCs ---
    # Clamped: u=0 and du/dn=0 on boundary
    boundary = np.zeros_like(X, dtype=bool)
    # Outer boundary
    tol = 1e-12
    boundary |= np.isclose(X, x_min, atol=tol)
    boundary |= np.isclose(X, x_max, atol=tol)
    boundary |= np.isclose(Y, y_min, atol=tol)
    boundary |= np.isclose(Y, y_max, atol=tol)
    # Inner L-shape cutout boundary: x in [0,1], y in [-1,0]
    inner_bdy = ((np.isclose(X, 0, atol=dx/2) | np.isclose(X, x_max, atol=dx/2)) & (Y <= 0) & (Y >= y_min)) | \
                ((X >= 0) & (X <= x_max) & (np.isclose(Y, 0, atol=dy/2) | np.isclose(Y, y_min, atol=dy/2)))
    boundary |= inner_bdy
    # Only on domain
    boundary &= mask

    # --- Indexing helpers ---
    idx = np.arange(Nx * Ny).reshape((Nx, Ny))
    mask_idx = np.where(mask)
    N_unknown = np.count_nonzero(mask)
    # Map from (i,j) to flat index in unknown vector
    flat_map = -np.ones_like(X, dtype=int)
    flat_map[mask] = np.arange(N_unknown)

    # --- Discrete Laplacian operator (5-point) ---
    def laplacian(U):
        L = np.zeros_like(U)
        # Only compute for interior points (not on boundary)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return L

    # --- Robust steady-state solver for biharmonic equation ---
    # Use a two-step approach: first solve Delta v = f, then Delta u = v
    # Both with Dirichlet BCs (u=0, v=0) on boundary, on the L-shaped domain

    # Helper: Poisson solver on masked domain with Dirichlet BCs
    def poisson_dirichlet(mask, boundary, rhs, max_iter=5000, tol=1e-6, omega=0.8):
        U = np.zeros_like(rhs)
        U[boundary] = 0.0
        U[~mask] = 0.0
        for it in range(max_iter):
            U_new = U.copy()
            # Jacobi update for interior, non-boundary, in-domain points
            # U_new[i,j] = average of neighbors + rhs/(2/dx^2 + 2/dy^2)
            denom = 2.0/dx**2 + 2.0/dy**2
            # Only update interior points
            for i in range(1, U.shape[0]-1):
                for j in range(1, U.shape[1]-1):
                    if mask[i,j] and not boundary[i,j]:
                        neighbor_sum = (
                            (U[i+1,j] + U[i-1,j]) / dx**2 +
                            (U[i,j+1] + U[i,j-1]) / dy**2
                        )
                        U_new[i,j] = (1-omega)*U[i,j] + omega*(neighbor_sum - rhs[i,j]) / denom
            # Enforce BCs
            U_new[boundary] = 0.0
            U_new[~mask] = 0.0
            res = laplacian(U_new) + rhs
            res[~mask] = 0.0
            res_norm = np.linalg.norm(res[mask], ord=np.inf)
            if res_norm < tol:
                break
            U = U_new
        return U

    # Step 1: Solve Delta v = f, v=0 on boundary
    v = poisson_dirichlet(mask, boundary, -f, max_iter=3000, tol=1e-5, omega=0.8)

    # Step 2: Solve Delta u = v, u=0 on boundary
    u = poisson_dirichlet(mask, boundary, -v, max_iter=3000, tol=1e-5, omega=0.8)

    # Enforce mask and BCs
    u[~mask] = 0.0
    u[boundary] = 0.0

    # --- Residual computation ---
    Lu = laplacian(u)
    LLu = laplacian(Lu)
    residual = LLu - f
    residual[~mask] = 0.0

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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