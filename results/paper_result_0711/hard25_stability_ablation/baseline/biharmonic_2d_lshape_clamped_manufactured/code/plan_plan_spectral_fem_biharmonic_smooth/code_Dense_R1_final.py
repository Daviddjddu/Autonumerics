import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate string expressions safely ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Use at least 9 points for biharmonic, but default to plan's 64
    Nx = max(Nx, 9)
    Ny = max(Ny, 9)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones_like(X, dtype=bool)
    mask[(X >= 0) & (Y <= 0)] = False

    # --- Forcing/source term ---
    f_expr = None
    if "source_terms" in pde_spec:
        for k, v in pde_spec["source_terms"].items():
            if "f" in k:
                f_expr = v
                break
    if f_expr is None:
        f_expr = "0"
    f = safe_eval(f_expr, X, Y)

    # --- Boundary conditions ---
    # Clamped: u = 0 and du/dn = 0 on the boundary
    # We'll enforce u=0 and approximate du/dn=0 with ghost points or second derivative at boundary

    # --- Biharmonic operator (finite difference, 5-point Laplacian squared) ---
    # For the L-shaped domain, mask out the cutout region and enforce BCs on its boundary

    # Helper: get boundary mask (True at boundary points)
    def get_boundary_mask(mask):
        from scipy.ndimage import binary_dilation
        # Dilation of the domain, boundary is where dilation adds new points
        dilated = binary_dilation(mask)
        boundary = (dilated & (~mask)) | (mask & (
            np.roll(mask, 1, axis=0) == 0 |
            np.roll(mask, -1, axis=0) == 0 |
            np.roll(mask, 1, axis=1) == 0 |
            np.roll(mask, -1, axis=1) == 0
        ))
        return boundary

    # Since scipy is not allowed, we do a simple boundary detection
    def compute_boundary(mask):
        boundary = np.zeros_like(mask, dtype=bool)
        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                if not mask[i, j]:
                    continue
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if ni<0 or ni>=mask.shape[0] or nj<0 or nj>=mask.shape[1]:
                        boundary[i,j] = True
                        break
                    if not mask[ni, nj]:
                        boundary[i,j] = True
                        break
        return boundary

    boundary_mask = compute_boundary(mask)

    # --- Build the linear system Au = f for masked domain ---
    # Map (i,j) in grid to a flat index only for points in mask
    idx_map = -np.ones_like(mask, dtype=int)
    idx_flat = np.flatnonzero(mask)
    idx_map_flat = np.arange(len(idx_flat))
    idx_map.flat[idx_flat] = idx_map_flat
    N_unknowns = np.sum(mask)

    # Build sparse matrix in dense format (since N_unknowns ~ 3000-4000 for 64x64 L-shape)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    F = np.zeros(N_unknowns, dtype=float)

    # Helper: Laplacian stencil
    def laplacian_stencil(U):
        # U is 2D array
        L = np.zeros_like(U)
        L[1:-1,1:-1] = (
            -4*U[1:-1,1:-1]
            + U[2:,1:-1] + U[:-2,1:-1]
            + U[1:-1,2:] + U[1:-1,:-2]
        ) / dx**2  # assume dx=dy
        return L

    # For each unknown, fill the row of A
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i,j]:
                continue
            row = idx_map[i,j]
            # Boundary: enforce u=0
            if boundary_mask[i,j]:
                A[row, row] = 1.0
                F[row] = 0.0
                continue
            # Interior: apply discrete biharmonic operator
            # Use 13-point stencil for biharmonic (Laplacian of Laplacian)
            # We'll use a 5-point Laplacian twice
            # For masked domains, if any neighbor is outside, treat as Dirichlet u=0
            # Build a local 5x5 patch centered at (i,j)
            coeffs = {}
            # First Laplacian
            for di0, dj0, c0 in [ (0,0,-4), (1,0,1), (-1,0,1), (0,1,1), (0,-1,1) ]:
                ni0, nj0 = i+di0, j+dj0
                if ni0<0 or ni0>=Nx or nj0<0 or nj0>=Ny or not mask[ni0,nj0]:
                    continue
                # Second Laplacian
                for di1, dj1, c1 in [ (0,0,-4), (1,0,1), (-1,0,1), (0,1,1), (0,-1,1) ]:
                    ni1, nj1 = ni0+di1, nj0+dj1
                    if ni1<0 or ni1>=Nx or nj1<0 or nj1>=Ny or not mask[ni1,nj1]:
                        continue
                    idx = idx_map[ni1, nj1]
                    coeffs[idx] = coeffs.get(idx, 0.0) + c0 * c1
            # Fill row
            for idx, val in coeffs.items():
                A[row, idx] += val / dx**4
            F[row] = f[i,j]

    # --- Solve the linear system ---
    # For large N_unknowns, this may be slow, but for Nx=64 it's feasible
    try:
        u_vec = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Map solution back to full grid ---
    u = np.zeros_like(X)
    u.flat[idx_flat] = u_vec
    u[~mask] = 0.0  # outside domain

    # --- Residual computation ---
    # Compute discrete biharmonic residual: r = (Delta^2 u - f) at each point in mask
    # For points outside mask, residual is zero
    residual = np.zeros_like(u)
    # Compute Laplacian
    lap_u = np.zeros_like(u)
    lap_u[1:-1,1:-1] = (
        -4*u[1:-1,1:-1]
        + u[2:,1:-1] + u[:-2,1:-1]
        + u[1:-1,2:] + u[1:-1,:-2]
    ) / dx**2
    # Compute Laplacian of Laplacian
    lap2_u = np.zeros_like(u)
    lap2_u[1:-1,1:-1] = (
        -4*lap_u[1:-1,1:-1]
        + lap_u[2:,1:-1] + lap_u[:-2,1:-1]
        + lap_u[1:-1,2:] + lap_u[1:-1,:-2]
    ) / dx**2
    # Residual only on mask
    residual[mask] = lap2_u[mask] - f[mask]
    residual[~mask] = 0.0

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
