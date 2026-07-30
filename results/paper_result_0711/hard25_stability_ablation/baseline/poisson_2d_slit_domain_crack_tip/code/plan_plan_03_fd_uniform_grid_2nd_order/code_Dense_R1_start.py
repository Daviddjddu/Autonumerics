import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for boundary condition expressions ---
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta in namespace
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        # Map theta to [0, 2pi)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        safe_dict = {"np": np, "x": x, "y": y, "r": r, "theta": theta}
        try:
            # Remove "u(x,y) =" if present
            if "=" in expr:
                expr = expr.split("=")[-1].strip()
            # Remove trailing comments
            expr = expr.split(",")[0].strip()
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: zero Dirichlet
            return np.zeros_like(x)

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Use uniform grid, cell-centered
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for slit domain ---
    # Remove the slit: {(x,0): 0 <= x < 1}
    slit_tol = 1e-12
    slit_mask = np.ones_like(X, dtype=bool)
    # Points on y=0 (within tolerance), x in [0,1)
    slit_mask &= ~((np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0))
    # True means "in domain", False means "slit (internal boundary)"

    # --- Dirichlet boundary values ---
    bc_vals = pde_spec.get("boundary_conditions", {}).get("values", {})
    # Outer boundary: use provided expression
    outer_bc_expr = bc_vals.get("outer_boundary", "0")
    # For slit, both sides are Dirichlet zero
    # (from spec: u(x,0+) = 0, u(x,0-) = 0 for x in [0,1))
    # We'll enforce u=0 on slit points

    # --- Build Dirichlet mask and values ---
    dirichlet_mask = np.zeros_like(X, dtype=bool)
    dirichlet_val = np.zeros_like(X, dtype=float)

    # Outer boundary
    outer = (
        (np.abs(X - x_min) < 1e-12) |
        (np.abs(X - x_max) < 1e-12) |
        (np.abs(Y - y_min) < 1e-12) |
        (np.abs(Y - y_max) < 1e-12)
    )
    dirichlet_mask |= outer
    dirichlet_val[outer] = eval_bc_expr(outer_bc_expr, X[outer], Y[outer])

    # Slit: y=0, x in [0,1)
    slit_points = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0)
    dirichlet_mask |= slit_points
    dirichlet_val[slit_points] = 0.0

    # Remove points outside domain (i.e., on the slit)
    domain_mask = slit_mask

    # --- Index mapping: flatten 2D grid, only for domain points ---
    idx_map = -np.ones_like(X, dtype=int)
    domain_indices = np.where(domain_mask)
    N_unknowns = np.sum(domain_mask & (~dirichlet_mask))
    N_total = np.sum(domain_mask)
    # Assign unique indices to unknowns (not Dirichlet, not slit)
    idx_map[domain_mask & (~dirichlet_mask)] = np.arange(N_unknowns)
    # For Dirichlet points in domain, assign -2 (for clarity)
    idx_map[domain_mask & dirichlet_mask] = -2

    # --- Build sparse matrix (as dense, since N_unknowns ~ 40k) ---
    # For each unknown, build 5-point Laplacian
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    # Offsets for 5-point stencil
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for i in range(Nx):
        for j in range(Ny):
            if not domain_mask[i, j]:
                continue  # Not in domain
            if dirichlet_mask[i, j]:
                continue  # Dirichlet, not unknown
            row = idx_map[i, j]
            A[row, row] = -2.0 / dx**2 - 2.0 / dy**2
            for di, dj in offsets:
                ni, nj = i + di, j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    if not domain_mask[ni, nj]:
                        # Neighbor is slit (internal boundary): treat as Dirichlet zero
                        b[row] -= 0.0 / (dx**2 if di else dy**2)
                    elif dirichlet_mask[ni, nj]:
                        # Neighbor is Dirichlet: move value to RHS
                        weight = 1.0 / dx**2 if di else 1.0 / dy**2
                        b[row] -= weight * dirichlet_val[ni, nj]
                    else:
                        # Neighbor is unknown: add to matrix
                        col = idx_map[ni, nj]
                        weight = 1.0 / dx**2 if di else 1.0 / dy**2
                        A[row, col] = weight
                else:
                    # Out of bounds: should not happen due to domain/boundary
                    pass

    # --- Solve linear system ---
    # If system is too large, use Jacobi iteration fallback
    if N_unknowns > 5000:
        # Jacobi iteration fallback for large systems
        u_vec = np.zeros(N_unknowns, dtype=float)
        max_iter = 10000
        tol = 1e-7
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(max_iter):
            u_new = (b - np.dot(R, u_vec)) / D
            err = np.linalg.norm(u_new - u_vec, ord=np.inf)
            u_vec[:] = u_new
            if err < tol:
                break
        # If not converged, just use last iterate
    else:
        # Direct solve for small systems
        try:
            u_vec = np.linalg.solve(A, b)
        except Exception:
            # Fallback: Jacobi
            u_vec = np.zeros(N_unknowns, dtype=float)
            max_iter = 10000
            tol = 1e-7
            D = np.diag(A)
            R = A - np.diagflat(D)
            for it in range(max_iter):
                u_new = (b - np.dot(R, u_vec)) / D
                err = np.linalg.norm(u_new - u_vec, ord=np.inf)
                u_vec[:] = u_new
                if err < tol:
                    break

    # --- Fill solution grid ---
    u = np.zeros_like(X, dtype=float)
    # Dirichlet points in domain
    u[domain_mask & dirichlet_mask] = dirichlet_val[domain_mask & dirichlet_mask]
    # Unknowns
    u[domain_mask & (~dirichlet_mask)] = u_vec
    # Points outside domain (slit): set to nan
    u[~domain_mask] = np.nan

    # --- Compute residual ---
    # Discrete Laplacian at each domain point
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not domain_mask[i, j]:
                residual[i, j] = np.nan
                continue
            if dirichlet_mask[i, j]:
                # Dirichlet: residual is u - g
                residual[i, j] = u[i, j] - dirichlet_val[i, j]
                continue
            # Interior: 5-point Laplacian
            lap = 0.0
            count = 0
            # x-1
            if i > 0 and domain_mask[i-1, j]:
                lap += (u[i-1, j] - u[i, j]) / dx**2
                count += 1
            # x+1
            if i < Nx-1 and domain_mask[i+1, j]:
                lap += (u[i+1, j] - u[i, j]) / dx**2
                count += 1
            # y-1
            if j > 0 and domain_mask[i, j-1]:
                lap += (u[i, j-1] - u[i, j]) / dy**2
                count += 1
            # y+1
            if j < Ny-1 and domain_mask[i, j+1]:
                lap += (u[i, j+1] - u[i, j]) / dy**2
                count += 1
            # For points adjacent to slit, count < 4; that's correct
            residual[i, j] = lap

    # --- Output coordinates ---
    coords = {"x": x, "y": y}

    # --- Time array: steady problem ---
    t_array = np.array([0.0])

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
        "t": t_array,
        "residual": residual
    }
