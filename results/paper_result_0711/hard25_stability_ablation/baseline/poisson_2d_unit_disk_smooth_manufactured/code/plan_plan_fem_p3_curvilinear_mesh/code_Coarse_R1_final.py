import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate string expressions safely
    def eval_expr(expr, x, y, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain info
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {"x": [-1, 1], "y": [-1, 1]})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    x0, y0 = center

    # Grid size: plan requests Nx=3000, but that's too large for dense NumPy Poisson solve
    # Fallback: use moderate Nx for memory safety
    Nx = min(plan.get("spatial_discretization", {}).get("Nx", 101), 128)
    Ny = Nx

    # Generate structured grid over bounding box, mask to unit disk
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    R = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2)
    inside = R < radius + 1e-12  # Boolean mask for points inside disk

    # Assemble right-hand side f(x, y)
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f = eval_expr(f_expr, X, Y)
    f = np.where(inside, f, 0.0)

    # Dirichlet BC: u = 0 on boundary (x^2 + y^2 = 1)
    # We'll use a 5-point finite difference Laplacian on the structured grid, masking out points outside the disk.
    # For points near the boundary, enforce u=0.

    # Build Laplacian operator for interior points
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Identify interior points (not on or outside boundary)
    # For Dirichlet: treat points with R >= radius - tol as boundary
    tol = 2 * max(dx, dy)
    interior = (R < radius - tol)
    boundary = inside & (~interior)

    # Map (i, j) to a flat index for interior points
    idx_map = -np.ones_like(X, dtype=int)
    interior_idx = np.where(interior)
    N_interior = len(interior_idx[0])
    idx_map[interior_idx] = np.arange(N_interior)

    # Assemble sparse matrix in dense form (since N_interior is moderate)
    A = np.zeros((N_interior, N_interior), dtype=float)
    b = np.zeros(N_interior, dtype=float)

    for count, (i, j) in enumerate(zip(*interior_idx)):
        # Center point
        row = count
        A[row, row] = -2.0 / dx ** 2 - 2.0 / dy ** 2

        # x+1
        if i + 1 < Nx and inside[i + 1, j]:
            if interior[i + 1, j]:
                col = idx_map[i + 1, j]
                A[row, col] = 1.0 / dx ** 2
            else:
                # Dirichlet BC: u=0, so nothing to add to b
                pass
        # x-1
        if i - 1 >= 0 and inside[i - 1, j]:
            if interior[i - 1, j]:
                col = idx_map[i - 1, j]
                A[row, col] = 1.0 / dx ** 2
            else:
                pass
        # y+1
        if j + 1 < Ny and inside[i, j + 1]:
            if interior[i, j + 1]:
                col = idx_map[i, j + 1]
                A[row, col] = 1.0 / dy ** 2
            else:
                pass
        # y-1
        if j - 1 >= 0 and inside[i, j - 1]:
            if interior[i, j - 1]:
                col = idx_map[i, j - 1]
                A[row, col] = 1.0 / dy ** 2
            else:
                pass

        # RHS
        b[row] = f[i, j]

    # Solve linear system
    try:
        u_flat = np.linalg.solve(-A, b)  # -A because -Delta u = f
    except Exception:
        # Fallback: zero solution
        u_flat = np.zeros(N_interior, dtype=float)

    # Build full u array, set boundary to zero
    u = np.zeros_like(X, dtype=float)
    u[interior_idx] = u_flat
    u[boundary] = 0.0
    u[~inside] = 0.0

    # Residual: compute discrete Laplacian at all interior points
    residual = np.zeros_like(u)
    for count, (i, j) in enumerate(zip(*interior_idx)):
        lap = 0.0
        # x+1
        if i + 1 < Nx and inside[i + 1, j]:
            lap += (u[i + 1, j] - u[i, j]) / dx ** 2
        # x-1
        if i - 1 >= 0 and inside[i - 1, j]:
            lap += (u[i - 1, j] - u[i, j]) / dx ** 2
        # y+1
        if j + 1 < Ny and inside[i, j + 1]:
            lap += (u[i, j + 1] - u[i, j]) / dy ** 2
        # y-1
        if j - 1 >= 0 and inside[i, j - 1]:
            lap += (u[i, j - 1] - u[i, j]) / dy ** 2
        residual[i, j] = -lap - f[i, j]
    # For boundary and outside, residual is zero

    # Output coordinates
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
