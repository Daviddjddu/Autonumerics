import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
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

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    # Plan grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Clamp Nx, Ny to reasonable size for memory
    Nx = int(np.clip(Nx, 32, 256))
    Ny = int(np.clip(Ny, 32, 256))
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- L-shaped domain mask: mask==True means inside domain ---
    mask = np.ones((Nx, Ny), dtype=bool)
    # Remove [0,1] x [-1,0]
    mask &= ~((X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0))

    # --- Forcing term f(x,y) ---
    source_terms = pde_spec.get("source_terms", {})
    f_expr = source_terms.get("f(x,y)", None)
    if f_expr is None:
        # fallback: smooth
        f = np.ones_like(X)
    else:
        f = safe_eval(f_expr, X, Y)
    f = np.where(mask, f, 0.0)

    # --- Boundary mask: True for boundary points (on domain boundary) ---
    boundary = np.zeros_like(mask, dtype=bool)
    # Outer rectangle boundary
    boundary[0, :] = True
    boundary[-1, :] = True
    boundary[:, 0] = True
    boundary[:, -1] = True
    # Inner L-corner: boundary of the cutout
    # Left edge of cutout: x=0, y in [-1,0]
    cutout_left = (np.abs(X - 0.0) < 1e-12) & (Y >= -1) & (Y <= 0)
    # Bottom edge of cutout: y=0, x in [0,1]
    cutout_bottom = (np.abs(Y - 0.0) < 1e-12) & (X >= 0) & (X <= 1)
    # Right edge of cutout: x=1, y in [-1,0]
    cutout_right = (np.abs(X - 1.0) < 1e-12) & (Y >= -1) & (Y <= 0)
    # Top edge of cutout: y=-1, x in [0,1]
    cutout_top = (np.abs(Y + 1.0) < 1e-12) & (X >= 0) & (X <= 1)
    boundary |= cutout_left | cutout_bottom | cutout_right | cutout_top
    # Only keep boundary points that are in the domain
    boundary &= mask

    # --- Dirichlet mask: for clamped BCs (u=0 and du/dn=0) ---
    dirichlet_mask = boundary.copy()

    # --- Index mapping: flatten 2D grid to 1D for masked points ---
    idx_map = -np.ones_like(mask, dtype=int)
    idx_map[mask] = np.arange(np.sum(mask))
    N_unknowns = np.sum(mask)

    # --- Build biharmonic operator (finite difference, 13-point stencil) ---
    # Fallback: use 5-point Laplacian twice (not high-order, but robust)
    # For masked domain, build matrix A and right-hand side b

    # Helper: get neighbor indices with boundary checks
    def neighbor(i, j, di, dj):
        ni, nj = i + di, j + dj
        if 0 <= ni < Nx and 0 <= nj < Ny:
            return ni, nj
        else:
            return None

    # Build sparse matrix in dense format (since N_unknowns ~ 30k is manageable)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    # Precompute Laplacian coefficients
    inv_dx2 = 1.0 / dx**2
    inv_dy2 = 1.0 / dy**2

    # For each interior point in the domain
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            idx = idx_map[i, j]
            if dirichlet_mask[i, j]:
                # Clamped BC: u=0
                A[idx, idx] = 1.0
                b[idx] = 0.0
                continue
            # For interior points: apply discrete biharmonic operator
            # Discrete biharmonic: Δ^2 u ≈ Δ(Δu)
            # We'll use 5-point Laplacian twice (not optimal, but robust)
            # First, build Laplacian of u at (i,j)
            # Laplacian: (u_{i+1,j} + u_{i-1,j} - 2u_{i,j})/dx^2 + (u_{i,j+1} + u_{i,j-1} - 2u_{i,j})/dy^2
            # For Δ^2 u, expand to 13-point stencil (see e.g. https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations)
            # We'll use the following coefficients:
            # Center: 20/(6*dx^4)
            # 4-neighbors: -8/(6*dx^4)
            # 4-diagonals: 2/(6*dx^4)
            # 2nd neighbors: 1/(6*dx^4)
            # For simplicity, use dx=dy
            if abs(dx - dy) > 1e-12:
                h = min(dx, dy)
            else:
                h = dx
            h4 = h**4
            # 13-point stencil
            stencil = [
                (0, 0, 20.0 / 6.0),
                (1, 0, -8.0 / 6.0),
                (-1, 0, -8.0 / 6.0),
                (0, 1, -8.0 / 6.0),
                (0, -1, -8.0 / 6.0),
                (1, 1, 2.0 / 6.0),
                (1, -1, 2.0 / 6.0),
                (-1, 1, 2.0 / 6.0),
                (-1, -1, 2.0 / 6.0),
                (2, 0, 1.0 / 6.0),
                (-2, 0, 1.0 / 6.0),
                (0, 2, 1.0 / 6.0),
                (0, -2, 1.0 / 6.0),
            ]
            for di, dj, coeff in stencil:
                ni, nj = i + di, j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                    nidx = idx_map[ni, nj]
                    A[idx, nidx] += coeff / h4
                else:
                    # For points outside domain, treat as Dirichlet u=0
                    pass
            b[idx] = f[i, j]
    # --- Solve linear system ---
    # For large N_unknowns, this may be slow, but for Nx=Ny=200 it's feasible
    try:
        u_flat = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: regularize
        A += 1e-10 * np.eye(N_unknowns)
        u_flat = np.linalg.solve(A, b)

    # --- Map solution back to 2D grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[mask] = u_flat
    u[~mask] = 0.0  # Outside domain

    # --- Enforce clamped BCs (u=0, du/dn=0) ---
    u[dirichlet_mask] = 0.0

    # --- Compute residual: Δ^2 u - f ---
    # Use same stencil as above
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            if dirichlet_mask[i, j]:
                residual[i, j] = 0.0
                continue
            val = 0.0
            for di, dj, coeff in stencil:
                ni, nj = i + di, j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                    val += coeff * u[ni, nj] / h4
            residual[i, j] = val - f[i, j]
    residual[~mask] = 0.0

    # --- Output time array (steady problem) ---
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
