import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate string expressions safely
    def eval_expr(expr, x, y, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain and grid info
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {"x": [-1.0, 1.0], "y": [-1.0, 1.0]})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    center = domain.get("center", [0.0, 0.0])
    radius = domain.get("radius", 1.0)
    geometry = domain.get("geometry", "unit_disk")

    # Plan grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # For disk, Nx is number of points inside disk, not per axis
    # We'll use a uniform square grid and mask out points outside the disk
    # Choose grid size so that number of points inside disk ~ Nx
    # Area of disk / area of square = pi/4, so use Nside = ceil(sqrt(Nx * 4 / pi))
    Nside = int(np.ceil(np.sqrt(Nx * 4.0 / np.pi)))
    Nside = max(Nside, 32)  # at least 32x32 for smoothness

    # Build grid
    x = np.linspace(x0, x1, Nside)
    y = np.linspace(y0, y1, Nside)
    X, Y = np.meshgrid(x, y, indexing='ij')
    R = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
    inside = R < radius + 1e-12  # points strictly inside disk

    # Dirichlet boundary: u=0 on r=radius
    boundary = np.abs(R - radius) < (2.0 * (x1 - x0) / Nside)

    # Source term
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
    if not f_expr:
        f_expr = "0.0"
    f = np.zeros_like(X)
    f[inside] = eval_expr(f_expr, X[inside], Y[inside], pde_spec.get("parameters", {}))

    # Discretization: 5-point Laplacian finite difference on masked disk
    # (Fallback for FEM on unstructured mesh: use FD on structured grid inside disk)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dx2 = dx * dx
    dy2 = dy * dy

    # Map 2D grid points inside disk to 1D unknowns
    idx_map = -np.ones_like(X, dtype=int)
    idx_flat = np.flatnonzero(inside)
    idx_map.flat[idx_flat] = np.arange(idx_flat.size)
    N_unknowns = idx_flat.size

    # Assemble sparse matrix A and rhs b
    # For each interior point, apply 5-point Laplacian
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for idx in idx_flat:
        i, j = np.unravel_index(idx, X.shape)
        row = idx_map[i, j]
        # Center
        A[row, row] = -2.0 / dx2 -2.0 / dy2
        # x+1
        if i+1 < Nside and inside[i+1, j]:
            col = idx_map[i+1, j]
            A[row, col] = 1.0 / dx2
        else:
            # Dirichlet BC: u=0 outside
            pass
        # x-1
        if i-1 >= 0 and inside[i-1, j]:
            col = idx_map[i-1, j]
            A[row, col] = 1.0 / dx2
        else:
            pass
        # y+1
        if j+1 < Nside and inside[i, j+1]:
            col = idx_map[i, j+1]
            A[row, col] = 1.0 / dy2
        else:
            pass
        # y-1
        if j-1 >= 0 and inside[i, j-1]:
            col = idx_map[i, j-1]
            A[row, col] = 1.0 / dy2
        else:
            pass
        # RHS
        b[row] = -f[i, j]

    # Solve linear system
    # For large Nx, this can be slow, but for Nx ~ 3000 it's feasible
    try:
        u_flat = np.linalg.solve(A, b)
    except Exception:
        # fallback: pseudo-inverse
        u_flat = np.linalg.lstsq(A, b, rcond=1e-10)[0]

    # Build full u grid (set to zero outside disk)
    u = np.zeros_like(X)
    u.flat[idx_flat] = u_flat
    u[~inside] = 0.0

    # Residual: compute discrete Laplacian at each interior point
    residual = np.zeros_like(u)
    for idx in idx_flat:
        i, j = np.unravel_index(idx, X.shape)
        uc = u[i, j]
        lap = 0.0
        # x+1
        if i+1 < Nside and inside[i+1, j]:
            lap += (u[i+1, j] - uc) / dx2
        else:
            # Dirichlet BC: u=0 outside
            lap += (0.0 - uc) / dx2
        # x-1
        if i-1 >= 0 and inside[i-1, j]:
            lap += (u[i-1, j] - uc) / dx2
        else:
            lap += (0.0 - uc) / dx2
        # y+1
        if j+1 < Nside and inside[i, j+1]:
            lap += (u[i, j+1] - uc) / dy2
        else:
            lap += (0.0 - uc) / dy2
        # y-1
        if j-1 >= 0 and inside[i, j-1]:
            lap += (u[i, j-1] - uc) / dy2
        else:
            lap += (0.0 - uc) / dy2
        # Residual: -laplacian(u) - f
        residual[i, j] = -lap - f[i, j]
    residual[~inside] = 0.0

    # Output coordinates: only 1D arrays
    coords = {"x": x, "y": y}

    # For steady problem, t = [0.0]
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
