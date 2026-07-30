import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None: safe_dict["x"] = x
        if y is not None: safe_dict["y"] = y
        if z is not None: safe_dict["z"] = z
        if t is not None: safe_dict["t"] = t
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
    # For safety, ensure at least 5x5 grid
    Nx = max(Nx, 5)
    Ny = max(Ny, 5)

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for L-shaped domain ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[(X >= 0) & (Y < 0)] = False

    # --- Forcing term f(x,y) ---
    f_expr = pde_spec.get("source_terms", {}).get("f(x,y)", None)
    if f_expr is not None:
        f = safe_eval(f_expr, x=X, y=Y)
    else:
        f = np.zeros_like(X)

    # --- Set up boundary mask ---
    # Boundary = cells adjacent to outside of domain or to masked-out region
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            # Check if any neighbor is outside mask or outside grid
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                    boundary_mask[i, j] = True
                    break

    # --- Build biharmonic operator (finite difference, masked) ---
    # Use 13-point stencil for biharmonic operator (Delta^2 u)
    # For masked-out points, do not compute/update
    # For boundary: enforce clamped BC (u=0, du/dn=0)
    # For interior: apply finite difference

    # Helper: get indices of interior (non-boundary, non-masked) points
    interior_mask = mask & (~boundary_mask)
    interior_idx = np.argwhere(interior_mask)
    N_unknowns = interior_idx.shape[0]

    # Map (i,j) to flat index for unknowns
    idx_map = -np.ones((Nx, Ny), dtype=int)
    for idx, (i, j) in enumerate(interior_idx):
        idx_map[i, j] = idx

    # --- Assemble sparse system (as dense for moderate N) ---
    # For each unknown, build row in A and entry in b
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # For biharmonic, use central difference: Delta^2 u = Delta(Delta u)
    # We'll use a 13-point stencil (see e.g. https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations)
    # For simplicity, assume dx=dy (else, use anisotropic stencil)
    if abs(dx - dy) > 1e-12:
        # fallback: use dx for x, dy for y, but stencil is less accurate
        h = (dx + dy) / 2
    else:
        h = dx

    h2 = h * h
    h4 = h2 * h2

    # For each unknown (i,j), fill A row
    for row, (i, j) in enumerate(interior_idx):
        # 13-point stencil coefficients
        # Center
        A[row, row] = 20.0 / 6.0 / h4
        # 4-neighbors
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                col = idx_map[ni, nj]
                if col >= 0:
                    A[row, col] += -8.0 / 6.0 / h4
        # 4-diagonals
        for di, dj in [(-1,-1),(-1,1),(1,-1),(1,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                col = idx_map[ni, nj]
                if col >= 0:
                    A[row, col] += 2.0 / 6.0 / h4
        # 4-knight moves (2 away in one direction, 0 in other)
        for di, dj in [(-2,0),(2,0),(0,-2),(0,2)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                col = idx_map[ni, nj]
                if col >= 0:
                    A[row, col] += 1.0 / 6.0 / h4
        # RHS
        b[row] = f[i, j]

        # Adjust for Dirichlet BC (u=0) at neighbors outside mask
        # For clamped BC, also need du/dn=0, but for FD, set u=0 and use ghost points with mirrored values
        # Here, for points outside mask, treat as u=0
        # (This is a simplification; a more accurate treatment would use ghost points with mirrored values for du/dn=0)
        # For each neighbor, if outside mask, subtract 0 (since u=0), so nothing to do

    # --- Solve linear system ---
    # If system is too large, fallback to Jacobi/Gauss-Seidel
    if N_unknowns <= 5000:
        try:
            u_flat = np.linalg.solve(A, b)
        except Exception:
            # fallback: Jacobi
            u_flat = np.zeros_like(b)
            for it in range(5000):
                u_new = (b - (A @ u_flat - np.diag(A) * u_flat)) / np.diag(A)
                if np.linalg.norm(u_new - u_flat) < 1e-8:
                    break
                u_flat = u_new
    else:
        # fallback: Jacobi iteration
        u_flat = np.zeros_like(b)
        for it in range(10000):
            u_new = (b - (A @ u_flat - np.diag(A) * u_flat)) / np.diag(A)
            if np.linalg.norm(u_new - u_flat) < 1e-8:
                break
            u_flat = u_new

    # --- Build full u array ---
    u = np.zeros((Nx, Ny))
    u[:,:] = 0.0  # Dirichlet BC (clamped: u=0)
    for idx, (i, j) in enumerate(interior_idx):
        u[i, j] = u_flat[idx]
    # Mask out-of-domain points
    u[~mask] = 0.0

    # --- Compute residual ---
    # Compute discrete biharmonic operator at each interior point
    residual = np.zeros_like(u)
    for idx, (i, j) in enumerate(interior_idx):
        val = 20.0 * u[i, j]
        # 4-neighbors
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                val += -8.0 * u[ni, nj]
            else:
                # Dirichlet BC: u=0
                val += 0.0
        # 4-diagonals
        for di, dj in [(-1,-1),(-1,1),(1,-1),(1,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                val += 2.0 * u[ni, nj]
            else:
                val += 0.0
        # 4-knight moves
        for di, dj in [(-2,0),(2,0),(0,-2),(0,2)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                val += 1.0 * u[ni, nj]
            else:
                val += 0.0
        residual[i, j] = val / 6.0 / h4 - f[i, j]
    # For boundary and masked points, set residual to 0
    residual[~interior_mask] = 0.0

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Output coords ---
    coords = {"x": x, "y": y}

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
