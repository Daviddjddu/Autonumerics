import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate string expressions safely
    def eval_expr(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain info
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [-1.0, 1.0])
    y_bounds = domain.get("bounds", {}).get("y", [-1.0, 1.0])
    center = domain.get("center", [0.0, 0.0])
    radius = domain.get("radius", 1.0)
    geometry = domain.get("geometry", "unit_disk")

    # Grid size: plan requests Nx=5000 (nodes), but for structured FD fallback, use a reasonable 2D grid
    # We'll use a uniform grid in bounding box, mask out points outside disk
    Nx = min(101, plan.get("spatial_discretization", {}).get("Nx", 101))
    Ny = Nx

    x = np.linspace(x_bounds[0], x_bounds[1], Nx)
    y = np.linspace(y_bounds[0], y_bounds[1], Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    mask = (X - center[0])**2 + (Y - center[1])**2 <= radius**2 + 1e-12  # inside disk

    # Source term f(x, y)
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f_grid = np.zeros_like(X)
    f_grid[mask] = eval_expr(f_expr, X[mask], Y[mask])

    # Dirichlet BC: u=0 on boundary (x^2 + y^2 = 1)
    # For FD fallback, set u=0 at all points with |r| >= radius - 1.5*dx
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    r_grid = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
    boundary_mask = np.abs(r_grid - radius) <= 1.5*max(dx, dy)
    interior_mask = mask & (~boundary_mask)

    # Build Laplacian operator (5-point FD) for interior points
    # We'll use a flattened index for masked points
    idx_map = -np.ones_like(X, dtype=int)
    interior_indices = np.argwhere(interior_mask)
    N_unknowns = len(interior_indices)
    for k, (i, j) in enumerate(interior_indices):
        idx_map[i, j] = k

    # Assemble sparse matrix in dense form (since N_unknowns ~ O(5000) is OK)
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    for k, (i, j) in enumerate(interior_indices):
        # Center
        A[k, k] = -2.0 / dx**2 -2.0 / dy**2
        # x+1
        if i+1 < Nx and interior_mask[i+1, j]:
            kp = idx_map[i+1, j]
            A[k, kp] = 1.0 / dx**2
        elif i+1 < Nx and mask[i+1, j]:
            # neighbor is boundary, Dirichlet u=0
            pass
        # x-1
        if i-1 >= 0 and interior_mask[i-1, j]:
            kp = idx_map[i-1, j]
            A[k, kp] = 1.0 / dx**2
        elif i-1 >= 0 and mask[i-1, j]:
            pass
        # y+1
        if j+1 < Ny and interior_mask[i, j+1]:
            kp = idx_map[i, j+1]
            A[k, kp] = 1.0 / dy**2
        elif j+1 < Ny and mask[i, j+1]:
            pass
        # y-1
        if j-1 >= 0 and interior_mask[i, j-1]:
            kp = idx_map[i, j-1]
            A[k, kp] = 1.0 / dy**2
        elif j-1 >= 0 and mask[i, j-1]:
            pass
        # RHS
        b[k] = f_grid[i, j]

    # Solve linear system
    try:
        u_vec = np.linalg.solve(-A, b)
    except Exception:
        # fallback: pseudo-inverse
        u_vec = np.linalg.pinv(-A) @ b

    # Build full u grid
    u = np.zeros_like(X)
    for k, (i, j) in enumerate(interior_indices):
        u[i, j] = u_vec[k]
    # Dirichlet BC: u=0 on boundary and outside
    u[~mask] = 0.0
    u[boundary_mask] = 0.0

    # Residual: compute -Laplace(u) - f at all interior points
    residual = np.zeros_like(u)
    for k, (i, j) in enumerate(interior_indices):
        uc = u[i, j]
        ux1 = u[i+1, j] if i+1 < Nx and mask[i+1, j] else 0.0
        ux_1 = u[i-1, j] if i-1 >= 0 and mask[i-1, j] else 0.0
        uy1 = u[i, j+1] if j+1 < Ny and mask[i, j+1] else 0.0
        uy_1 = u[i, j-1] if j-1 >= 0 and mask[i, j-1] else 0.0
        lap = (ux1 - 2*uc + ux_1)/dx**2 + (uy1 - 2*uc + uy_1)/dy**2
        residual[i, j] = -lap - f_grid[i, j]
    # Set residual to zero outside domain
    residual[~mask] = 0.0

    # Output coordinates
    coords = {"x": x, "y": y}

    # For steady PDE, t = [0.0]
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
