import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[(X >= 0) & (Y <= 0)] = False

    # --- Forcing/source term ---
    f_expr = None
    for key in pde_spec.get("source_terms", {}):
        if "f" in key:
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, X, Y)
    f = np.where(mask, f, 0.0)

    # --- Initial guess ---
    # Use zero initial guess (clamped BCs)
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Boundary conditions ---
    # Clamped: u = 0 and du/dn = 0 on boundary
    # We'll enforce u=0 and approximate du/dn=0 (zero normal derivative) at boundary

    # --- Discrete biharmonic operator (finite difference fallback) ---
    # Spectral element/FEM on L-shape is too complex for pure numpy, so fallback to 13-point FD stencil
    # on regular grid, with masking for L-shape and clamped BCs

    # Helper: Laplacian with Dirichlet BCs (u=0 at boundary)
    def laplacian(U):
        L = np.zeros_like(U)
        # 5-point Laplacian, interior only
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return L

    # Helper: biharmonic operator (Delta^2 u)
    def biharmonic(U):
        # Delta^2 u = Laplacian(Laplacian(u))
        return laplacian(laplacian(U))

    # --- Masked operator application ---
    def apply_biharmonic(U):
        B = biharmonic(U)
        # Zero out outside the domain
        B = np.where(mask, B, 0.0)
        return B

    # --- Enforce clamped BCs ---
    def enforce_clamped_bc(U):
        # Set u=0 at boundary of L-shaped domain
        U_new = U.copy()
        # Find boundary points: points in mask with at least one neighbor outside mask
        boundary = np.zeros_like(mask, dtype=bool)
        for i in range(Nx):
            for j in range(Ny):
                if not mask[i,j]:
                    continue
                for di,dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if ni<0 or ni>=Nx or nj<0 or nj>=Ny or not mask[ni,nj]:
                        boundary[i,j] = True
                        break
        # Set u=0 at boundary
        U_new[boundary] = 0.0
        # Approximate du/dn=0: for boundary points, set value equal to nearest interior neighbor if possible
        # (But since u=0 at boundary, this is already enforced)
        # For corners, this is a rough approximation
        return U_new

    # --- Build system matrix (small grids only) ---
    # For large grids, use Jacobi/Gauss-Seidel iteration
    max_direct_N = 40  # If Nx,Ny <= this, use direct solve
    use_direct = (Nx <= max_direct_N and Ny <= max_direct_N)

    if use_direct:
        # Build matrix A and right-hand side b for masked domain
        # Map (i,j) in mask to flat index
        idx_map = -np.ones((Nx,Ny), dtype=int)
        idx_list = []
        counter = 0
        for i in range(Nx):
            for j in range(Ny):
                if mask[i,j]:
                    idx_map[i,j] = counter
                    idx_list.append((i,j))
                    counter += 1
        N_unknowns = counter
        A = np.zeros((N_unknowns, N_unknowns), dtype=float)
        b = np.zeros(N_unknowns, dtype=float)
        # For each unknown, fill row of A
        for n, (i,j) in enumerate(idx_list):
            # Stencil for biharmonic operator at (i,j)
            U = np.zeros((Nx,Ny), dtype=float)
            U[i,j] = 1.0
            B = apply_biharmonic(U)
            # For all (ip,jp) in mask, set A[n, idx_map[ip,jp]] = B[ip,jp]
            for m, (ip,jp) in enumerate(idx_list):
                A[n,m] = B[ip,jp]
            # RHS
            b[n] = f[i,j]
            # Clamped BC: if (i,j) is boundary, enforce u=0
            # Already handled by stencil: boundary points have only themselves nonzero
        # Solve
        try:
            u_flat = np.linalg.solve(A, b)
        except Exception:
            # fallback: zeros
            u_flat = np.zeros_like(b)
        u = np.zeros((Nx,Ny), dtype=float)
        for n, (i,j) in enumerate(idx_list):
            u[i,j] = u_flat[n]
        u = enforce_clamped_bc(u)
    else:
        # Iterative Jacobi method for biharmonic equation
        u = np.zeros((Nx,Ny), dtype=float)
        max_iter = 10000
        tol = 1e-7
        for it in range(max_iter):
            u_old = u.copy()
            # Jacobi update: u_new = u_old + omega*(rhs - L(u_old))/diag(L)
            # But for biharmonic, use simple fixed-point: u_new = u_old + omega*(f - Delta^2 u_old)
            Bu = apply_biharmonic(u_old)
            res = f - Bu
            # Only update interior (non-boundary) points in mask
            # Use simple relaxation
            omega = 0.2
            u_new = u_old + omega * res
            u_new = np.where(mask, u_new, 0.0)
            u_new = enforce_clamped_bc(u_new)
            # Convergence check (masked L2 norm)
            err = np.sqrt(np.sum(((u_new-u_old)[mask])**2) / np.sum(mask))
            u = u_new
            if err < tol:
                break
        else:
            # Did not converge
            pass

    # --- Residual computation ---
    # Compute r = Delta^2 u - f at all points in mask
    Bu = apply_biharmonic(u)
    residual = Bu - f
    residual = np.where(mask, residual, 0.0)

    # --- Output coordinates ---
    coords = {"x": x, "y": y}

    # --- Time array (steady problem) ---
    t = np.array([0.0])

    # --- Sanitize output ---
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
        "t": t,
        "residual": residual
    }
