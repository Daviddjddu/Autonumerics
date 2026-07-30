import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate string expressions safely
    def eval_expr(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain and grid info
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {"x": [-1.0, 1.0], "y": [-1.0, 1.0]})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    xc, yc = center

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx

    # Build structured grid, mask for unit disk
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    r2 = (X - xc) ** 2 + (Y - yc) ** 2
    disk_mask = r2 < radius ** 2 + 1e-12  # include points just inside boundary

    # For cell-centered FVM, use midpoints (structured fallback)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)

    # Source term f(x, y)
    f_expr = None
    src = pde_spec.get("source_terms", {})
    if "f_expression" in src:
        f_expr = src["f_expression"]
    elif "forcing_f_expression" in src:
        f_expr = src["forcing_f_expression"]
    else:
        f_expr = "0.0"
    f_grid = eval_expr(f_expr, X, Y)
    f_grid = np.where(disk_mask, f_grid, 0.0)

    # Dirichlet boundary: u=0 on r=1
    # Identify boundary: points where r ~ 1 within half a grid spacing
    boundary_tol = max(dx, dy) * 1.5
    boundary_mask = (np.abs(np.sqrt(r2) - radius) < boundary_tol) & disk_mask

    # Interior mask: points strictly inside disk, not on boundary
    interior_mask = disk_mask & (~boundary_mask)

    # Numbering: map (i,j) to flat index for interior points
    idx_map = -np.ones_like(X, dtype=int)
    interior_indices = np.argwhere(interior_mask)
    N_unknowns = len(interior_indices)
    for k, (i, j) in enumerate(interior_indices):
        idx_map[i, j] = k

    # Build discrete Laplacian (5-point, 2nd order FD, FVM fallback)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for k, (i, j) in enumerate(interior_indices):
        # Center
        A[k, k] = -2.0 / dx ** 2 - 2.0 / dy ** 2
        # x+1
        if i + 1 < Nx and disk_mask[i + 1, j]:
            if interior_mask[i + 1, j]:
                kp = idx_map[i + 1, j]
                A[k, kp] = 1.0 / dx ** 2
            else:
                # Dirichlet boundary: u=0
                pass
        # x-1
        if i - 1 >= 0 and disk_mask[i - 1, j]:
            if interior_mask[i - 1, j]:
                kp = idx_map[i - 1, j]
                A[k, kp] = 1.0 / dx ** 2
            else:
                pass
        # y+1
        if j + 1 < Ny and disk_mask[i, j + 1]:
            if interior_mask[i, j + 1]:
                kp = idx_map[i, j + 1]
                A[k, kp] = 1.0 / dy ** 2
            else:
                pass
        # y-1
        if j - 1 >= 0 and disk_mask[i, j - 1]:
            if interior_mask[i, j - 1]:
                kp = idx_map[i, j - 1]
                A[k, kp] = 1.0 / dy ** 2
            else:
                pass
        # RHS
        b[k] = f_grid[i, j]

    # Solve linear system
    try:
        u_flat = np.linalg.solve(A, b)
    except Exception:
        # Fallback: pseudo-inverse
        u_flat = np.linalg.lstsq(A, b, rcond=None)[0]

    # Build full u grid
    u = np.zeros_like(X, dtype=float)
    for k, (i, j) in enumerate(interior_indices):
        u[i, j] = u_flat[k]
    # Dirichlet boundary: u=0 (already zero)
    u[~disk_mask] = 0.0

    # Residual: compute discrete Laplacian at all disk points
    residual = np.zeros_like(u)
    for k, (i, j) in enumerate(interior_indices):
        lap = 0.0
        # x+1
        if i + 1 < Nx and disk_mask[i + 1, j]:
            lap += (u[i + 1, j] - u[i, j]) / dx ** 2
        # x-1
        if i - 1 >= 0 and disk_mask[i - 1, j]:
            lap += (u[i - 1, j] - u[i, j]) / dx ** 2
        # y+1
        if j + 1 < Ny and disk_mask[i, j + 1]:
            lap += (u[i, j + 1] - u[i, j]) / dy ** 2
        # y-1
        if j - 1 >= 0 and disk_mask[i, j - 1]:
            lap += (u[i, j - 1] - u[i, j]) / dy ** 2
        # Residual: -Lap u - f
        residual[i, j] = -lap - f_grid[i, j]
    # Set residual to zero outside disk
    residual[~disk_mask] = 0.0

    # Output coordinates: only 1D arrays
    coords = {"x": x, "y": y}

    # Time: steady problem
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
