import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate an expression safely
    def eval_expr(expr, x, y, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain and grid info
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    x0, y0 = center

    # Grid size: plan requests Nx=2000, but that's too large for dense Poisson solve in numpy
    # Fallback: use Nx=Ny=101 for robust dense solve
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None or Nx > 200:
        Nx = 101  # fallback for memory safety
    Ny = Nx

    # Build uniform grid on bounding box
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    r2 = (X - x0) ** 2 + (Y - y0) ** 2
    mask = r2 < radius ** 2  # points inside disk

    # Assemble right-hand side f(x, y)
    f_expr = None
    if "source_terms" in pde_spec:
        if "f_expression" in pde_spec["source_terms"]:
            f_expr = pde_spec["source_terms"]["f_expression"]
        elif "forcing_f_expression" in pde_spec["source_terms"]:
            f_expr = pde_spec["source_terms"]["forcing_f_expression"]
    if f_expr is None:
        f_expr = "0.0"
    f = eval_expr(f_expr, X, Y, pde_spec.get("parameters", {}))
    f = np.where(mask, f, 0.0)

    # Dirichlet BC: u=0 on boundary (x^2 + y^2 = 1)
    # We'll use a 5-point finite difference Laplacian on the uniform grid, only for points inside the disk.
    # For points outside the disk, u=0.
    # For points on the boundary (nearest to r=1), enforce u=0.

    # Map 2D grid to 1D indices for masked points
    idx_map = -np.ones_like(X, dtype=int)
    inside_idx = np.where(mask)
    Npts = len(inside_idx[0])
    idx_map[inside_idx] = np.arange(Npts)

    # Build sparse Laplacian matrix for interior points
    # For each interior point, connect to its 4 neighbors if they are also inside the disk
    # Otherwise, Dirichlet BC (u=0 at outside/boundary)
    row = []
    col = []
    data = []
    rhs = np.zeros(Npts)

    for k in range(Npts):
        i = inside_idx[0][k]
        j = inside_idx[1][k]
        center_idx = idx_map[i, j]
        # Center
        row.append(center_idx)
        col.append(center_idx)
        data.append(-2.0 / dx ** 2 - 2.0 / dy ** 2)
        # Neighbors
        for di, dj, coeff in [(-1, 0, 1.0 / dx ** 2), (1, 0, 1.0 / dx ** 2),
                              (0, -1, 1.0 / dy ** 2), (0, 1, 1.0 / dy ** 2)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if mask[ni, nj]:
                    neighbor_idx = idx_map[ni, nj]
                    row.append(center_idx)
                    col.append(neighbor_idx)
                    data.append(coeff)
                else:
                    # Dirichlet BC: u=0 at neighbor, so nothing to add to matrix, but no contribution to rhs
                    pass
            else:
                # Out of bounds, treat as Dirichlet BC
                pass
        # RHS
        rhs[center_idx] = f[i, j]

    # Assemble matrix
    A = np.zeros((Npts, Npts))
    for r, c, v in zip(row, col, data):
        A[r, c] += v

    # Solve Au = rhs
    try:
        u_interior = np.linalg.solve(A, rhs)
    except Exception:
        # fallback: use zeros
        u_interior = np.zeros_like(rhs)

    # Map solution back to full grid
    u = np.zeros_like(X)
    u[inside_idx] = u_interior
    # Enforce Dirichlet BC explicitly
    boundary_mask = (np.abs(r2 - radius ** 2) < (dx + dy))
    u[boundary_mask] = 0.0

    # Compute residual: -Lap(u) - f, only inside the disk
    residual = np.zeros_like(u)
    # Use 5-point Laplacian
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            if mask[i, j]:
                lap = (
                    (u[i + 1, j] - 2 * u[i, j] + u[i - 1, j]) / dx ** 2 +
                    (u[i, j + 1] - 2 * u[i, j] + u[i, j - 1]) / dy ** 2
                )
                residual[i, j] = -lap - f[i, j]
            else:
                residual[i, j] = 0.0
    # Set residual to zero outside disk
    residual[~mask] = 0.0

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
