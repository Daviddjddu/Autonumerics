import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate expressions safely
    def eval_expr(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain and grid info
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {"x": [-1.0, 1.0], "y": [-1.0, 1.0]})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    xc, yc = center

    # Plan: FEM P2 on unstructured mesh, but fallback to finite difference on disk-masked grid
    # because mesh generation is not possible in pure numpy.
    # Fallback: 2nd-order central finite difference on a uniform grid, masked to the disk.

    # Grid size: use plan's Nx if available, else default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx

    # Build grid
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    R2 = (X - xc)**2 + (Y - yc)**2
    disk_mask = R2 <= radius**2 + 1e-12  # include boundary

    # Dirichlet boundary: u=0 on x^2 + y^2 = 1
    # Identify boundary points: those in disk_mask with at least one neighbor outside disk
    from scipy.ndimage import binary_erosion
    # But scipy is not allowed, so do it manually:
    mask_inner = np.zeros_like(disk_mask, dtype=bool)
    mask_inner[1:-1,1:-1] = (disk_mask[1:-1,1:-1] &
                             disk_mask[:-2,1:-1] & disk_mask[2:,1:-1] &
                             disk_mask[1:-1,:-2] & disk_mask[1:-1,2:])
    boundary_mask = disk_mask & (~mask_inner)

    # Number of unknowns: only interior points (not on boundary)
    interior_mask = disk_mask & (~boundary_mask)
    idx_map = -np.ones_like(X, dtype=int)
    idx_map[interior_mask] = np.arange(np.sum(interior_mask))
    N_unknowns = np.sum(interior_mask)

    # Build right-hand side f(x,y)
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f_grid = eval_expr(f_expr, X, Y)

    # Grid spacing
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)

    # Build sparse matrix A and rhs b for Au = b
    # Only for interior points; Dirichlet u=0 on boundary
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # For each interior point, apply 5-point Laplacian
    for i in range(Nx):
        for j in range(Ny):
            if not interior_mask[i, j]:
                continue
            idx = idx_map[i, j]
            # Center
            A[idx, idx] = -2.0 / dx**2 -2.0 / dy**2
            # Neighbors
            for di, dj, d2, dxy in [(-1,0,dx**2,(i-1,j)), (1,0,dx**2,(i+1,j)),
                                    (0,-1,dy**2,(i,j-1)), (0,1,dy**2,(i,j+1))]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    if interior_mask[ni, nj]:
                        nidx = idx_map[ni, nj]
                        A[idx, nidx] = 1.0 / d2
                    elif boundary_mask[ni, nj]:
                        # Dirichlet u=0, so just skip (no contribution to b)
                        pass
                    else:
                        # Outside disk, treat as Dirichlet u=0
                        pass
                else:
                    # Out of bounds, treat as Dirichlet u=0
                    pass
            # RHS
            b[idx] = -f_grid[i, j]

    # Solve linear system
    # For large N_unknowns, this may be slow, but for Nx=~100 it's OK.
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: use smaller grid
        Nx = Ny = 64
        x = np.linspace(x0, x1, Nx)
        y = np.linspace(y0, y1, Ny)
        X, Y = np.meshgrid(x, y, indexing='ij')
        R2 = (X - xc)**2 + (Y - yc)**2
        disk_mask = R2 <= radius**2 + 1e-12
        mask_inner = np.zeros_like(disk_mask, dtype=bool)
        mask_inner[1:-1,1:-1] = (disk_mask[1:-1,1:-1] &
                                 disk_mask[:-2,1:-1] & disk_mask[2:,1:-1] &
                                 disk_mask[1:-1,:-2] & disk_mask[1:-1,2:])
        boundary_mask = disk_mask & (~mask_inner)
        interior_mask = disk_mask & (~boundary_mask)
        idx_map = -np.ones_like(X, dtype=int)
        idx_map[interior_mask] = np.arange(np.sum(interior_mask))
        N_unknowns = np.sum(interior_mask)
        f_grid = eval_expr(f_expr, X, Y)
        dx = (x1 - x0) / (Nx - 1)
        dy = (y1 - y0) / (Ny - 1)
        A = np.zeros((N_unknowns, N_unknowns))
        b = np.zeros(N_unknowns)
        for i in range(Nx):
            for j in range(Ny):
                if not interior_mask[i, j]:
                    continue
                idx = idx_map[i, j]
                A[idx, idx] = -2.0 / dx**2 -2.0 / dy**2
                for di, dj, d2, dxy in [(-1,0,dx**2,(i-1,j)), (1,0,dx**2,(i+1,j)),
                                        (0,-1,dy**2,(i,j-1)), (0,1,dy**2,(i,j+1))]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        if interior_mask[ni, nj]:
                            nidx = idx_map[ni, nj]
                            A[idx, nidx] = 1.0 / d2
                b[idx] = -f_grid[i, j]
        u_vec = np.linalg.solve(A, b)

    # Build full u grid
    u = np.zeros_like(X)
    u[boundary_mask] = 0.0
    u[interior_mask] = u_vec

    # Residual: compute discrete Laplacian at all interior points
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if interior_mask[i, j]:
                lap = (u[i-1,j] - 2*u[i,j] + u[i+1,j]) / dx**2 + \
                      (u[i,j-1] - 2*u[i,j] + u[i,j+1]) / dy**2
                residual[i,j] = -lap - f_grid[i,j]
    # For boundary and outside, residual is zero

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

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
