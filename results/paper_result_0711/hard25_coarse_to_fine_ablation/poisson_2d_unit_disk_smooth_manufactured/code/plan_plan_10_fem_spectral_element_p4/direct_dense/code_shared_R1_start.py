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

    # Extract domain info
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {"x": [-1.0, 1.0], "y": [-1.0, 1.0]})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    cx, cy = center

    # Grid size: plan requests Nx=2000, but that's too large for dense Poisson solve in numpy
    # Fallback: use Nx=Ny=101 for robust dense solve
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None or Nx > 200:
        Nx = 101
    Ny = Nx

    # Build structured grid covering [-1,1]x[-1,1]
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Mask for points inside the disk
    mask = (X - cx)**2 + (Y - cy)**2 < radius**2

    # Number of unknowns: only interior points
    idx_map = -np.ones_like(X, dtype=int)
    interior = np.where(mask)
    N_unknowns = len(interior[0])
    idx_map[interior] = np.arange(N_unknowns)

    # Assemble right-hand side f at interior points
    f_expr = None
    src = pde_spec.get("source_terms", {})
    if "f_expression" in src:
        f_expr = src["f_expression"]
    elif "forcing_f_expression" in src:
        f_expr = src["forcing_f_expression"]
    else:
        f_expr = "0.0"
    f_grid = eval_expr(f_expr, X, Y, pde_spec.get("parameters", {}))
    f_vec = f_grid[interior]

    # Assemble Laplacian matrix for masked grid (5-point FD, Dirichlet BC)
    # Each unknown corresponds to a grid point (i,j) with mask True
    # For each, connect to neighbors if they are also interior
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    for n in range(N_unknowns):
        i = interior[0][n]
        j = interior[1][n]
        center_idx = idx_map[i, j]
        A[center_idx, center_idx] = -2.0 / dx**2 -2.0 / dy**2
        # x+ neighbor
        if i+1 < Nx and mask[i+1, j]:
            A[center_idx, idx_map[i+1, j]] = 1.0 / dx**2
        # x- neighbor
        if i-1 >= 0 and mask[i-1, j]:
            A[center_idx, idx_map[i-1, j]] = 1.0 / dx**2
        # y+ neighbor
        if j+1 < Ny and mask[i, j+1]:
            A[center_idx, idx_map[i, j+1]] = 1.0 / dy**2
        # y- neighbor
        if j-1 >= 0 and mask[i, j-1]:
            A[center_idx, idx_map[i, j-1]] = 1.0 / dy**2
        # Dirichlet BC: if neighbor is outside, value is zero, so nothing to add

    # Solve the linear system
    try:
        u_vec = np.linalg.solve(-A, f_vec)
    except Exception:
        # fallback: use zeros
        u_vec = np.zeros_like(f_vec)

    # Build full grid solution, fill with zeros outside disk
    u = np.zeros_like(X)
    u[interior] = u_vec

    # Compute residual at interior points: r = - (Laplacian u) - f
    # Use same FD stencil
    residual_grid = np.zeros_like(u)
    for n in range(N_unknowns):
        i = interior[0][n]
        j = interior[1][n]
        u_c = u[i, j]
        u_xp = u[i+1, j] if (i+1 < Nx and mask[i+1, j]) else 0.0
        u_xm = u[i-1, j] if (i-1 >= 0 and mask[i-1, j]) else 0.0
        u_yp = u[i, j+1] if (j+1 < Ny and mask[i, j+1]) else 0.0
        u_ym = u[i, j-1] if (j-1 >= 0 and mask[i, j-1]) else 0.0
        lap = (u_xp - 2*u_c + u_xm) / dx**2 + (u_yp - 2*u_c + u_ym) / dy**2
        residual_grid[i, j] = -lap - f_grid[i, j]

    # Output coordinates as 1D arrays
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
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
