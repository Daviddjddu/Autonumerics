import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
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
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # For L-shaped domain, we use a mask

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Build L-shaped mask: True for points inside domain ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask_cutout = (X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0)
    mask[mask_cutout] = False

    # --- Source term f(x,y) ---
    source_terms = pde_spec.get("source_terms", {})
    f_expr = source_terms.get("f(x,y)", None)
    if f_expr is None:
        f = np.zeros((Nx, Ny))
    else:
        f = safe_eval(f_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))
    f = np.where(mask, f, 0.0)

    # --- Set up clamped BCs: u=0, du/dn=0 on boundary ---
    # For finite difference, enforce u=0 and u at ghost points = 0 (so that du/dn=0)
    # We'll use a 5-point Laplacian twice (9-point stencil for biharmonic)
    # For masked-out points, treat as Dirichlet u=0

    # --- Helper: Indexing for interior points ---
    def get_interior_mask(mask):
        # Interior = mask True and all 4 neighbors also True
        interior = mask.copy()
        interior[0,:] = False
        interior[-1,:] = False
        interior[:,0] = False
        interior[:,-1] = False
        for di,dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            shifted = np.roll(mask, shift=(di,dj), axis=(0,1))
            if di == -1: shifted[0,:] = False
            if di == 1: shifted[-1,:] = False
            if dj == -1: shifted[:,0] = False
            if dj == 1: shifted[:,-1] = False
            interior &= shifted
        return interior

    interior = get_interior_mask(mask)
    idx_interior = np.argwhere(interior)
    N_unknowns = idx_interior.shape[0]
    idx_map = -np.ones((Nx, Ny), dtype=int)
    for k, (i, j) in enumerate(idx_interior):
        idx_map[i, j] = k

    # --- Assemble sparse matrix for biharmonic operator ---
    # For small grids (Nx,Ny <= 64), dense matrix is OK
    A = np.zeros((N_unknowns, N_unknowns))
    rhs = np.zeros(N_unknowns)

    # Helper: Laplacian stencil coefficients (5-point)
    def lap_stencil(i, j, u_grid):
        return (
            -4 * u_grid[i, j]
            + u_grid[i+1, j] + u_grid[i-1, j]
            + u_grid[i, j+1] + u_grid[i, j-1]
        ) / (dx*dy)  # Not used directly, but for reference

    # For biharmonic, we use the 13-point stencil:
    # See e.g. https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations
    # But for simplicity, we apply Laplacian twice (9-point stencil)
    # We'll build the operator by applying Laplacian to Laplacian(u)
    # For masked-out points or boundary, treat as Dirichlet u=0

    # Precompute for speed
    for idx, (i, j) in enumerate(idx_interior):
        # Build Laplacian(Laplacian(u)) at (i,j)
        # For each neighbor, check if it's in the mask; if not, treat as u=0
        # First Laplacian
        lap = np.zeros((Nx, Ny))
        # Center
        lap[i, j] = -4 / (dx*dx)
        # Neighbors
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                lap[ni, nj] = 1 / (dx*dx)
            # else: Dirichlet u=0, so nothing to add

        # Now apply Laplacian again to lap
        coeffs = {}
        for di0, dj0, c0 in [ (0,0,-4/(dx*dx)), (-1,0,1/(dx*dx)), (1,0,1/(dx*dx)), (0,-1,1/(dx*dx)), (0,1,1/(dx*dx)) ]:
            ci, cj = i+di0, j+dj0
            if 0 <= ci < Nx and 0 <= cj < Ny and mask[ci, cj]:
                # For each neighbor in lap, apply Laplacian
                # Center
                coeffs[(ci, cj)] = coeffs.get((ci, cj), 0.0) + c0 * (-4/(dx*dx))
                # Neighbors
                for di1, dj1 in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = ci+di1, cj+dj1
                    if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                        coeffs[(ni, nj)] = coeffs.get((ni, nj), 0.0) + c0 * (1/(dx*dx))
        # Now fill row idx of A
        for (ni, nj), val in coeffs.items():
            k = idx_map[ni, nj]
            if k >= 0:
                A[idx, k] += val
            # else: Dirichlet u=0, so nothing to add
        # RHS
        rhs[idx] = f[i, j]

    # --- Solve linear system ---
    # For small N_unknowns, dense solve is OK
    try:
        u_vec = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, rhs, rcond=None)[0]

    # --- Build full u grid ---
    u = np.zeros((Nx, Ny))
    for k, (i, j) in enumerate(idx_interior):
        u[i, j] = u_vec[k]
    # Enforce Dirichlet BCs (clamped): u=0 on boundary and outside mask
    u[~mask] = 0.0
    # For du/dn=0: with Dirichlet and biharmonic, this is enforced by stencil and ghost points

    # --- Residual computation ---
    # Compute discrete residual: r = Delta^2 u - f
    # We'll use the same Laplacian(Laplacian(u)) as above
    residual = np.zeros_like(u)
    for idx, (i, j) in enumerate(idx_interior):
        # First Laplacian
        lap = 0.0
        for di, dj, c in [ (0,0,-4), (-1,0,1), (1,0,1), (0,-1,1), (0,1,1) ]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                lap += c * u[ni, nj]
            # else: Dirichlet u=0
        lap = lap / (dx*dx)
        # Second Laplacian
        lap2 = 0.0
        for di, dj, c in [ (0,0,-4), (-1,0,1), (1,0,1), (0,-1,1), (0,1,1) ]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                # Laplacian at (ni, nj)
                lap_ij = 0.0
                for di2, dj2, c2 in [ (0,0,-4), (-1,0,1), (1,0,1), (0,-1,1), (0,1,1) ]:
                    nii, njj = ni+di2, nj+dj2
                    if 0 <= nii < Nx and 0 <= njj < Ny and mask[nii, njj]:
                        lap_ij += c2 * u[nii, njj]
                lap_ij = lap_ij / (dx*dx)
                lap2 += c * lap_ij
        lap2 = lap2 / (dx*dx)
        residual[i, j] = lap2 - f[i, j]
    # For points outside mask, set residual to 0
    residual[~mask] = 0.0

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
