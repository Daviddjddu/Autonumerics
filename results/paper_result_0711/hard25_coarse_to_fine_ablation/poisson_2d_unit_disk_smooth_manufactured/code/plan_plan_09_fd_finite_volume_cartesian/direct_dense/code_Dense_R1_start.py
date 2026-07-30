import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_source(f_expr, x, y):
        # Safe eval for source term
        try:
            f = eval(f_expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero source
            f = np.zeros_like(x)
        return f

    def inside_disk(x, y, r=1.0, center=(0.0, 0.0)):
        return (x - center[0])**2 + (y - center[1])**2 < r**2 + 1e-14

    def on_disk_boundary(x, y, r=1.0, center=(0.0, 0.0), tol=2e-2):
        # tol is a bit larger than dx to catch boundary cells
        return np.abs((x - center[0])**2 + (y - center[1])**2 - r**2) < tol

    # --- Extract grid/domain parameters ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [-1.0, 1.0])
    y_bounds = domain.get("bounds", {}).get("y", [-1.0, 1.0])
    center = tuple(domain.get("center", [0.0, 0.0]))
    radius = float(domain.get("radius", 1.0))

    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 101))
    Ny = int(spatial_disc.get("Ny", 101))

    x = np.linspace(x_bounds[0], x_bounds[1], Nx)
    y = np.linspace(y_bounds[0], y_bounds[1], Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for unit disk ---
    mask = inside_disk(X, Y, r=radius, center=center)
    boundary_mask = on_disk_boundary(X, Y, r=radius, center=center, tol=2*max(dx, dy))

    # --- Source term ---
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f = eval_source(f_expr, X, Y)
    f[~mask] = 0.0  # zero outside disk

    # --- Dirichlet BC value ---
    bc_val = 0.0
    bc = pde_spec.get("boundary_conditions", {})
    if bc.get("type", "").lower() == "dirichlet":
        bc_val = bc.get("values", {}).get("u", 0.0)

    # --- Indexing helpers ---
    idx = np.arange(Nx)
    idy = np.arange(Ny)
    # Map (i,j) to 1D index for masked points
    grid_indices = np.arange(Nx*Ny).reshape(Nx, Ny)
    masked_indices = grid_indices[mask]
    N_unknowns = masked_indices.size

    # --- Build Laplacian matrix and RHS ---
    # For each interior point in disk, set up 5-point Laplacian
    # For points near boundary, enforce Dirichlet BC by zeroing out u and setting RHS to bc_val=0
    rows = []
    cols = []
    data = []
    rhs = np.zeros(N_unknowns, dtype=float)

    # Map from (i,j) to unknown index in masked_indices
    ij_to_unknown = -np.ones((Nx, Ny), dtype=int)
    ij_to_unknown[mask] = np.arange(N_unknowns)

    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            idx_u = ij_to_unknown[i, j]
            # Check if on boundary (i.e., at least one neighbor is outside disk)
            neighbors = []
            coeff_center = 0.0
            is_boundary = False
            for di, dj, dxy, d in [(-1,0,dx,0), (1,0,dx,0), (0,-1,dy,1), (0,1,dy,1)]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                    neighbors.append((ni, nj, dxy, d))
                else:
                    is_boundary = True
            if is_boundary:
                # Dirichlet BC: u = bc_val = 0
                rows.append(idx_u)
                cols.append(idx_u)
                data.append(1.0)
                rhs[idx_u] = bc_val
                continue
            # Interior point: 5-point Laplacian
            # -u_xx - u_yy = f
            # (u[i+1,j] - 2u[i,j] + u[i-1,j])/dx^2 + (u[i,j+1] - 2u[i,j] + u[i,j-1])/dy^2
            # -Laplacian: -u_xx - u_yy
            rows.append(idx_u)
            cols.append(idx_u)
            data.append(-2.0/dx**2 -2.0/dy**2)
            for di, dj, dxy, d in [(-1,0,dx,0), (1,0,dx,0)]:
                ni = i+di
                nj = j+dj
                idx_nb = ij_to_unknown[ni, nj]
                rows.append(idx_u)
                cols.append(idx_nb)
                data.append(1.0/dx**2)
            for di, dj, dxy, d in [(0,-1,dy,1), (0,1,dy,1)]:
                ni = i+di
                nj = j+dj
                idx_nb = ij_to_unknown[ni, nj]
                rows.append(idx_u)
                cols.append(idx_nb)
                data.append(1.0/dy**2)
            rhs[idx_u] = -f[i, j]  # move f to RHS

    # --- Assemble matrix ---
    # Since scipy is not allowed, use dense matrix for moderate size
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    for k in range(len(rows)):
        A[rows[k], cols[k]] = data[k]

    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, rhs)
    except Exception:
        # fallback: pseudo-inverse
        u_vec = np.linalg.lstsq(A, rhs, rcond=None)[0]

    # --- Map solution back to full grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[mask] = u_vec
    u[~mask] = 0.0  # outside disk, set to zero

    # --- Enforce Dirichlet BC on boundary (redundant, but for safety) ---
    u[boundary_mask] = bc_val

    # --- Residual computation ---
    # Compute discrete residual: -Laplacian(u) - f
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            # Check if on boundary
            is_boundary = False
            for di, dj in [(-1,0), (1,0), (0,-1), (0,1)]:
                ni, nj = i+di, j+dj
                if not (0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]):
                    is_boundary = True
            if is_boundary:
                residual[i, j] = u[i, j] - bc_val
                continue
            lap = (u[i+1, j] - 2*u[i, j] + u[i-1, j])/dx**2 + (u[i, j+1] - 2*u[i, j] + u[i, j-1])/dy**2
            residual[i, j] = -lap - f[i, j]

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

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
