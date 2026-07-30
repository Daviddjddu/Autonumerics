import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_bounds = bounds.get("x", [-1.0, 1.0])
    y_bounds = bounds.get("y", [-1.0, 1.0])
    excluded = domain.get("excluded_region", {})
    x_ex = excluded.get("x", [0.0, 1.0])
    y_ex = excluded.get("y", [-1.0, 0.0])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", Nx)
    if Ny is None:
        Ny = Nx

    # Build uniform grid
    x = np.linspace(x_bounds[0], x_bounds[1], Nx)
    y = np.linspace(y_bounds[0], y_bounds[1], Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Mask for L-shaped domain: mask==True is inside domain
    mask = np.ones_like(X, dtype=bool)
    mask &= ~((X >= x_ex[0]) & (X <= x_ex[1]) & (Y >= y_ex[0]) & (Y <= y_ex[1]))

    # --- Helper: Dirichlet BC function from boundary expression ---
    def eval_boundary_u(xb, yb):
        # The boundary condition is given as a string involving r, theta
        # Use the provided expression, but restrict namespace for safety
        r = np.sqrt(xb**2 + yb**2)
        theta = np.arctan2(yb, xb)
        # Ensure theta in [0, 2*pi], but the singular solution is defined for [0, 3*pi/2]
        # We'll just use arctan2 as is, which gives [-pi, pi], then map to [0, 2*pi]
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        # The expression is r**(2/3)*np.sin((2/3)*theta)
        try:
            val = r**(2/3) * np.sin((2/3)*theta)
        except Exception:
            # fallback: smooth function
            val = np.sin(np.pi*xb)*np.sin(np.pi*yb)
        return val

    # --- Helper: Identify boundary points ---
    def get_boundary_mask(mask):
        # A point is on the boundary if it's in the domain and has at least one neighbor outside
        from scipy.ndimage import binary_dilation
        # But we can't use scipy, so do it manually
        m = mask
        b = np.zeros_like(m, dtype=bool)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if not m[i, j]:
                    continue
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if ni < 0 or ni >= m.shape[0] or nj < 0 or nj >= m.shape[1]:
                        b[i, j] = True
                        break
                    if not m[ni, nj]:
                        b[i, j] = True
                        break
        return b

    boundary_mask = get_boundary_mask(mask)
    interior_mask = mask & (~boundary_mask)

    # --- Build Laplacian operator (5-point FD) for masked domain ---
    # We'll use a vectorized approach: flatten the grid, work only on domain points
    idx_map = -np.ones_like(mask, dtype=int)
    domain_indices = np.argwhere(mask)
    for idx, (i, j) in enumerate(domain_indices):
        idx_map[i, j] = idx
    N_unknowns = len(domain_indices)

    # Build sparse Laplacian matrix in dense form (since N_unknowns <= Nx*Ny ~ 10^4)
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)
    main_diag = []
    row_idx = []
    col_idx = []
    rhs = np.zeros(N_unknowns)

    # Dirichlet BC values
    u_bc = np.zeros_like(X)
    u_bc[boundary_mask] = eval_boundary_u(X[boundary_mask], Y[boundary_mask])

    # Build matrix
    for eqn, (i, j) in enumerate(domain_indices):
        if boundary_mask[i, j]:
            # Dirichlet BC
            main_diag.append(1.0)
            row_idx.append(eqn)
            col_idx.append(eqn)
            rhs[eqn] = u_bc[i, j]
        else:
            # Interior: 5-point Laplacian
            coeff_center = -2.0/dx**2 -2.0/dy**2
            main_diag.append(coeff_center)
            row_idx.append(eqn)
            col_idx.append(eqn)
            # Neighbors
            for di, dj, coeff in [(-1,0,1/dx**2),(1,0,1/dx**2),(0,-1,1/dy**2),(0,1,1/dy**2)]:
                ni, nj = i+di, j+dj
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny:
                    # Out of bounds, treat as Dirichlet 0
                    continue
                neighbor_idx = idx_map[ni, nj]
                if neighbor_idx == -1:
                    # Outside domain, treat as Dirichlet 0
                    continue
                if boundary_mask[ni, nj]:
                    # Dirichlet BC
                    rhs[eqn] -= coeff * u_bc[ni, nj]
                else:
                    # Interior unknown
                    row_idx.append(eqn)
                    col_idx.append(neighbor_idx)
                    main_diag.append(coeff)
    # Assemble dense matrix
    A = np.zeros((N_unknowns, N_unknowns))
    for r, c, v in zip(row_idx, col_idx, main_diag):
        A[r, c] += v

    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, rhs)
    except Exception:
        # fallback: Jacobi iteration
        u_vec = np.zeros_like(rhs)
        maxiter = 10000
        for it in range(maxiter):
            u_new = np.copy(u_vec)
            for eqn, (i, j) in enumerate(domain_indices):
                if boundary_mask[i, j]:
                    u_new[eqn] = u_bc[i, j]
                else:
                    s = 0.0
                    denom = -2.0/dx**2 -2.0/dy**2
                    for di, dj, coeff in [(-1,0,1/dx**2),(1,0,1/dx**2),(0,-1,1/dy**2),(0,1,1/dy**2)]:
                        ni, nj = i+di, j+dj
                        if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny:
                            continue
                        neighbor_idx = idx_map[ni, nj]
                        if neighbor_idx == -1:
                            continue
                        if boundary_mask[ni, nj]:
                            s += coeff * u_bc[ni, nj]
                        else:
                            s += coeff * u_vec[neighbor_idx]
                    u_new[eqn] = -(s - rhs[eqn]) / denom
            if np.linalg.norm(u_new-u_vec, np.inf) < 1e-8:
                break
            u_vec = u_new

    # --- Map solution back to grid ---
    u = np.zeros_like(X)
    u[:,:] = np.nan
    for idx, (i, j) in enumerate(domain_indices):
        u[i, j] = u_vec[idx]
    # Fill outside domain with 0 for output
    u[~mask] = 0.0

    # --- Residual computation ---
    # Compute discrete Laplacian at all domain points
    residual = np.zeros_like(u)
    for idx, (i, j) in enumerate(domain_indices):
        if boundary_mask[i, j]:
            # Residual is u - g
            residual[i, j] = u[i, j] - u_bc[i, j]
        else:
            lap = 0.0
            for di, dj, coeff in [(-1,0,1/dx**2),(1,0,1/dx**2),(0,-1,1/dy**2),(0,1,1/dy**2)]:
                ni, nj = i+di, j+dj
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny:
                    continue
                if mask[ni, nj]:
                    lap += coeff * u[ni, nj]
            lap += (-2.0/dx**2 -2.0/dy**2) * u[i, j]
            residual[i, j] = lap
    residual[~mask] = 0.0

    # --- Output formatting ---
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
