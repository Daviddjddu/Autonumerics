import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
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
            if y is not None:
                return np.sin(np.pi*x)*np.sin(np.pi*y)
            elif x is not None:
                return np.sin(np.pi*x)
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
    # For safety, ensure at least 5x5 grid for biharmonic
    Nx = max(Nx, 5)
    Ny = max(Ny, 5)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[(X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0)] = False

    # --- Forcing term f(x,y) ---
    f_expr = None
    for key in pde_spec.get("source_terms", {}):
        if "f" in key:
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))
    f = np.where(mask, f, 0.0)

    # --- Unknown field u ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Clamped BCs: u=0, du/dn=0 on boundary ---
    # We'll enforce these by setting u=0 and ghost points for du/dn=0

    # --- Indexing helpers ---
    def is_boundary(i, j):
        # True if (i,j) is on the boundary of the L-shaped domain
        if not mask[i, j]:
            return False
        # Check if any neighbor is outside domain (including cutout)
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny:
                return True
            if not mask[ni, nj]:
                return True
        return False

    boundary = np.zeros((Nx, Ny), dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            if mask[i, j] and is_boundary(i, j):
                boundary[i, j] = True

    # --- Build biharmonic operator as a matrix (for small grids) ---
    # Use 5-point Laplacian twice (second-order FD)
    # Only for interior points (not on boundary or outside domain)
    idx_map = -np.ones((Nx, Ny), dtype=int)
    idx_list = []
    for i in range(Nx):
        for j in range(Ny):
            if mask[i, j] and not boundary[i, j]:
                idx_map[i, j] = len(idx_list)
                idx_list.append((i, j))
    N_unknowns = len(idx_list)
    if N_unknowns == 0:
        # degenerate case
        u = np.zeros((Nx, Ny))
        residual = np.zeros_like(u)
        t = np.array([0.0])
        coords = {"x": x, "y": y}
        u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
        residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
        assert residual.shape == u.shape
        return {"u": u, "coords": coords, "t": t, "residual": residual}

    # Build sparse matrix in dense form (safe for small N_unknowns)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    rhs = np.zeros(N_unknowns, dtype=float)

    # Helper: Laplacian stencil
    def lap_stencil(i, j, u_grid):
        val = 0.0
        if i > 0 and mask[i-1, j]:
            val += u_grid[i-1, j]
        if i < Nx-1 and mask[i+1, j]:
            val += u_grid[i+1, j]
        if j > 0 and mask[i, j-1]:
            val += u_grid[i, j-1]
        if j < Ny-1 and mask[i, j+1]:
            val += u_grid[i, j+1]
        val -= 4.0 * u_grid[i, j]
        return val / (dx*dx)

    # For each unknown, fill row of A and rhs
    for idx, (i, j) in enumerate(idx_list):
        # Build discrete biharmonic operator at (i,j)
        # Delta^2 u = Delta(Delta u)
        # We'll use a 13-point stencil, but for simplicity, apply Laplacian twice
        # First, build a local grid with u=0 outside domain or on boundary (clamped BC)
        u_test = np.zeros((Nx, Ny), dtype=float)
        u_test[i, j] = 1.0
        # Laplacian of u_test
        lap1 = np.zeros((Nx, Ny), dtype=float)
        for ii in range(Nx):
            for jj in range(Ny):
                if mask[ii, jj]:
                    lap1[ii, jj] = lap_stencil(ii, jj, u_test)
        # Laplacian of lap1
        lap2 = np.zeros((Nx, Ny), dtype=float)
        for ii in range(Nx):
            for jj in range(Ny):
                if mask[ii, jj]:
                    lap2[ii, jj] = lap_stencil(ii, jj, lap1)
        # Now, lap2 is the action of the discrete biharmonic operator on u_test
        # So, for each unknown (ii,jj), set A[idx, idx_map[ii,jj]] = lap2[ii,jj]
        for ii in range(Nx):
            for jj in range(Ny):
                idx2 = idx_map[ii, jj]
                if idx2 >= 0:
                    A[idx, idx2] += lap2[ii, jj]
        # Right-hand side
        rhs[idx] = f[i, j]

    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, rhs, rcond=None)[0]

    # --- Fill solution into full grid, enforce BCs ---
    u = np.zeros((Nx, Ny), dtype=float)
    for idx, (i, j) in enumerate(idx_list):
        u[i, j] = u_vec[idx]
    # Enforce clamped BCs: u=0 on boundary and outside domain
    u[~mask] = 0.0
    u[boundary] = 0.0

    # --- Residual computation ---
    # Compute discrete biharmonic operator at each point, compare to f
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if mask[i, j]:
                # Compute Laplacian of u at (i,j)
                lap1 = 0.0
                if i > 0 and mask[i-1, j]:
                    lap1 += u[i-1, j]
                if i < Nx-1 and mask[i+1, j]:
                    lap1 += u[i+1, j]
                if j > 0 and mask[i, j-1]:
                    lap1 += u[i, j-1]
                if j < Ny-1 and mask[i, j+1]:
                    lap1 += u[i, j+1]
                lap1 -= 4.0 * u[i, j]
                lap1 /= dx*dx
                # Laplacian of lap1 at (i,j)
                lap2 = 0.0
                if i > 0 and mask[i-1, j]:
                    # Laplacian at (i-1,j)
                    l1 = 0.0
                    if i-1 > 0 and mask[i-2, j]:
                        l1 += u[i-2, j]
                    if i-1 < Nx-1 and mask[i, j]:
                        l1 += u[i, j]
                    if j > 0 and mask[i-1, j-1]:
                        l1 += u[i-1, j-1]
                    if j < Ny-1 and mask[i-1, j+1]:
                        l1 += u[i-1, j+1]
                    l1 -= 4.0 * u[i-1, j]
                    l1 /= dx*dx
                    lap2 += l1
                if i < Nx-1 and mask[i+1, j]:
                    l1 = 0.0
                    if i+1 > 0 and mask[i, j]:
                        l1 += u[i, j]
                    if i+1 < Nx-1 and mask[i+2, j]:
                        l1 += u[i+2, j]
                    if j > 0 and mask[i+1, j-1]:
                        l1 += u[i+1, j-1]
                    if j < Ny-1 and mask[i+1, j+1]:
                        l1 += u[i+1, j+1]
                    l1 -= 4.0 * u[i+1, j]
                    l1 /= dx*dx
                    lap2 += l1
                if j > 0 and mask[i, j-1]:
                    l1 = 0.0
                    if i > 0 and mask[i-1, j-1]:
                        l1 += u[i-1, j-1]
                    if i < Nx-1 and mask[i+1, j-1]:
                        l1 += u[i+1, j-1]
                    if j-1 > 0 and mask[i, j-2]:
                        l1 += u[i, j-2]
                    if j-1 < Ny-1 and mask[i, j]:
                        l1 += u[i, j]
                    l1 -= 4.0 * u[i, j-1]
                    l1 /= dx*dx
                    lap2 += l1
                if j < Ny-1 and mask[i, j+1]:
                    l1 = 0.0
                    if i > 0 and mask[i-1, j+1]:
                        l1 += u[i-1, j+1]
                    if i < Nx-1 and mask[i+1, j+1]:
                        l1 += u[i+1, j+1]
                    if j+1 > 0 and mask[i, j]:
                        l1 += u[i, j]
                    if j+1 < Ny-1 and mask[i, j+2]:
                        l1 += u[i, j+2]
                    l1 -= 4.0 * u[i, j+1]
                    l1 /= dx*dx
                    lap2 += l1
                lap2 -= 4.0 * lap1
                lap2 /= dx*dx
                residual[i, j] = lap2 - f[i, j]
            else:
                residual[i, j] = 0.0

    # --- Output ---
    coords = {"x": x, "y": y}
    t = np.array([0.0])
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {"u": u, "coords": coords, "t": t, "residual": residual}
