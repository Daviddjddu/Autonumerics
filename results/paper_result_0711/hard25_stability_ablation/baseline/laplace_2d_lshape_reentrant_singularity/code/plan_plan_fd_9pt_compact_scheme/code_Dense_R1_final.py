import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse grid and domain ---
    def get_grid_and_mask(Nx, Ny, x_bounds, y_bounds, excluded_x, excluded_y):
        x = np.linspace(x_bounds[0], x_bounds[1], Nx)
        y = np.linspace(y_bounds[0], y_bounds[1], Ny)
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Mask: True for points inside the L-shaped domain, False for excluded region
        mask = np.ones_like(X, dtype=bool)
        mask[(X >= excluded_x[0]) & (X <= excluded_x[1]) &
             (Y >= excluded_y[0]) & (Y <= excluded_y[1])] = False
        return x, y, X, Y, mask

    # --- Helper: Dirichlet BC from boundary expression ---
    def eval_boundary_u(X, Y):
        # r = sqrt(x^2 + y^2), theta = arctan2(y, x)
        r = np.sqrt(X**2 + Y**2)
        theta = np.arctan2(Y, X)
        # Ensure theta in [0, 2*pi], but for L-shape, theta in [0, 3*pi/2]
        # The boundary condition is u = r^{2/3} * sin(2/3*theta)
        # For r=0, set u=0 (singularity at origin)
        u_b = np.zeros_like(r)
        with np.errstate(divide='ignore', invalid='ignore'):
            u_b = np.where(r > 1e-14, r**(2/3) * np.sin((2/3)*theta), 0.0)
        return u_b

    # --- Helper: Apply Dirichlet BC to u and mask ---
    def apply_dirichlet_bc(u, mask, X, Y):
        # Set all boundary points (on the mask edge) to the Dirichlet BC
        boundary = get_boundary_mask(mask)
        u_bc = eval_boundary_u(X, Y)
        u[boundary] = u_bc[boundary]
        return u

    # --- Helper: Find boundary points in mask ---
    def get_boundary_mask(mask):
        # A point is on the boundary if it is in the domain and has a neighbor outside
        from scipy.ndimage import binary_dilation
        dilated = binary_dilation(mask)
        boundary = mask & (~(dilated & mask))
        return boundary

    # --- Helper: Laplacian operator with 9-point stencil (compact) ---
    def laplacian_9pt(u, dx, dy, mask):
        # 9-point Laplacian, only applied to interior (masked) points
        Nx, Ny = u.shape
        lap = np.zeros_like(u)
        # Coefficients for 9-point Laplacian (Strikwerda, eqn 3.2.13)
        # For uniform grid:
        # (1/6dx^2) * [4(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}) +
        #              (u_{i+1,j+1} + u_{i-1,j-1} + u_{i-1,j+1} + u_{i+1,j-1}) -
        #              20u_{i,j}]
        dx2 = dx*dx
        dy2 = dy*dy
        dxy2 = dx*dy
        # For simplicity, assume dx=dy
        h2 = dx2
        # Only apply to interior points (not on boundary)
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if not mask[i, j]:
                    continue
                # If any neighbor is outside domain, skip (will be handled by BC)
                if not (mask[i+1, j] and mask[i-1, j] and mask[i, j+1] and mask[i, j-1] and
                        mask[i+1, j+1] and mask[i-1, j-1] and mask[i-1, j+1] and mask[i+1, j-1]):
                    continue
                lap[i, j] = (
                    4*(u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1]) +
                    (u[i+1, j+1] + u[i-1, j-1] + u[i-1, j+1] + u[i+1, j-1]) -
                    20*u[i, j]
                ) / (6*h2)
        return lap

    # --- Helper: Build sparse matrix for masked Laplace operator ---
    def build_laplace_matrix(mask, dx):
        # Map (i,j) to flat index for masked points
        Nx, Ny = mask.shape
        idx_map = -np.ones_like(mask, dtype=int)
        idx_flat = np.flatnonzero(mask)
        idx_map.flat[idx_flat] = np.arange(len(idx_flat))
        N = len(idx_flat)
        # Build matrix in dense form (since N ~ 4800 is OK)
        A = np.zeros((N, N))
        # 9-point stencil coefficients
        h2 = dx*dx
        for i in range(Nx):
            for j in range(Ny):
                if not mask[i, j]:
                    continue
                row = idx_map[i, j]
                # Check if on boundary: if any neighbor is outside mask, treat as Dirichlet BC
                neighbors = [
                    (i+1, j), (i-1, j), (i, j+1), (i, j-1),
                    (i+1, j+1), (i-1, j-1), (i-1, j+1), (i+1, j-1)
                ]
                is_boundary = False
                for ni, nj in neighbors:
                    if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                        is_boundary = True
                        break
                if is_boundary:
                    # Dirichlet BC: u[i,j] = g
                    A[row, row] = 1.0
                    continue
                # Interior: 9-point stencil
                A[row, row] = -20/(6*h2)
                for ni, nj, coeff in [
                    (i+1, j, 4/(6*h2)), (i-1, j, 4/(6*h2)),
                    (i, j+1, 4/(6*h2)), (i, j-1, 4/(6*h2)),
                    (i+1, j+1, 1/(6*h2)), (i-1, j-1, 1/(6*h2)),
                    (i-1, j+1, 1/(6*h2)), (i+1, j-1, 1/(6*h2))
                ]:
                    col = idx_map[ni, nj]
                    A[row, col] += coeff
        return A, idx_map, idx_flat

    # --- Main body ---
    # 1. Grid and mask
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    x_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('x', [-1.0, 1.0])
    y_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('y', [-1.0, 1.0])
    excluded_x = pde_spec.get('domain', {}).get('excluded_region', {}).get('x', [0.0, 1.0])
    excluded_y = pde_spec.get('domain', {}).get('excluded_region', {}).get('y', [-1.0, 0.0])
    x, y, X, Y, mask = get_grid_and_mask(Nx, Ny, x_bounds, y_bounds, excluded_x, excluded_y)
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)

    # 2. Initial guess: zeros, then set Dirichlet BC
    u = np.zeros((Nx, Ny), dtype=float)
    u = apply_dirichlet_bc(u, mask, X, Y)

    # 3. Build Laplace matrix for masked domain
    try:
        from scipy.linalg import solve
        use_direct = True
    except ImportError:
        use_direct = False

    # Fallback: If scipy is not available, use Jacobi iteration
    # But since only numpy is allowed, we must use Jacobi/Gauss-Seidel
    # We'll use Jacobi iteration for robustness

    # 4. Prepare right-hand side (zero, except for Dirichlet BC)
    # For Dirichlet BC, set u = g on boundary, and for interior, solve Au = b
    # For boundary points, b = g
    # For interior, b = 0

    # Build matrix and mapping
    A, idx_map, idx_flat = build_laplace_matrix(mask, dx)
    N = len(idx_flat)
    b = np.zeros(N, dtype=float)
    # Set Dirichlet BC in b
    u_bc = eval_boundary_u(X, Y)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            row = idx_map[i, j]
            # If on boundary, set b = g
            neighbors = [
                (i+1, j), (i-1, j), (i, j+1), (i, j-1),
                (i+1, j+1), (i-1, j-1), (i-1, j+1), (i+1, j-1)
            ]
            is_boundary = False
            for ni, nj in neighbors:
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                    is_boundary = True
                    break
            if is_boundary:
                b[row] = u_bc[i, j]
            else:
                b[row] = 0.0

    # 5. Solve linear system (dense, since N~4800)
    # If N is too large, use Jacobi iteration
    if N <= 5000:
        # Direct dense solve
        try:
            u_vec = np.linalg.solve(A, b)
        except Exception:
            # Fallback: Jacobi iteration
            u_vec = np.zeros_like(b)
            maxiter = 10000
            tol = 1e-8
            D = np.diag(A)
            R = A - np.diagflat(D)
            for it in range(maxiter):
                u_new = (b - np.dot(R, u_vec)) / D
                if np.linalg.norm(u_new - u_vec, ord=np.inf) < tol:
                    u_vec = u_new
                    break
                u_vec = u_new
    else:
        # Jacobi iteration
        u_vec = np.zeros_like(b)
        maxiter = 20000
        tol = 1e-8
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(maxiter):
            u_new = (b - np.dot(R, u_vec)) / D
            if np.linalg.norm(u_new - u_vec, ord=np.inf) < tol:
                u_vec = u_new
                break
            u_vec = u_new

    # 6. Map solution vector back to grid
    u_sol = np.zeros((Nx, Ny), dtype=float)
    u_sol.flat[idx_flat] = u_vec
    # Set Dirichlet BC explicitly (for points not in mask, leave as zero)
    u_sol = apply_dirichlet_bc(u_sol, mask, X, Y)

    # 7. Residual: compute discrete Laplacian at all masked points
    lap_u = laplacian_9pt(u_sol, dx, dy, mask)
    residual = np.zeros_like(u_sol)
    # For interior points, residual = -lap_u (since -Delta u = 0)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            # If on boundary, residual = 0 (since Dirichlet BC is imposed)
            neighbors = [
                (i+1, j), (i-1, j), (i, j+1), (i, j-1),
                (i+1, j+1), (i-1, j-1), (i-1, j+1), (i+1, j-1)
            ]
            is_boundary = False
            for ni, nj in neighbors:
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                    is_boundary = True
                    break
            if is_boundary:
                residual[i, j] = 0.0
            else:
                residual[i, j] = -lap_u[i, j]

    # 8. Output
    u = np.asarray(u_sol, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {'x': x, 'y': y}
    t_array = np.array([0.0])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
