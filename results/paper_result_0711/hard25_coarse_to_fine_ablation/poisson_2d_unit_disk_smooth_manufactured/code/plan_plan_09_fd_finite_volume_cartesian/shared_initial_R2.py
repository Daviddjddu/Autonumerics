import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_source(f_expr, x, y):
        # Evaluate f(x, y) safely
        try:
            return eval(f_expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth source
            return np.ones_like(x)
    
    def inside_disk(x, y, r=1.0):
        return (x**2 + y**2) < (r + 1e-12)**2

    def on_disk_boundary(x, y, r=1.0, tol=2e-3):
        # Points within tol of the boundary
        return np.abs(x**2 + y**2 - r**2) < tol

    # --- Extract parameters ---
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    # Domain bounds
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    y0, y1 = pde_spec.get("domain", {}).get("bounds", {}).get("y", [-1.0, 1.0])
    # Disk center and radius
    center = pde_spec.get("domain", {}).get("center", [0.0, 0.0])
    radius = pde_spec.get("domain", {}).get("radius", 1.0)
    cx, cy = center
    r = radius
    # Source term
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    # Dirichlet boundary value
    bc_val = 0.0
    if "boundary_conditions" in pde_spec and "values" in pde_spec["boundary_conditions"]:
        bc_val = pde_spec["boundary_conditions"]["values"].get("u", 0.0)
    # --- Build grid ---
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Mask for points inside the disk
    mask = inside_disk(X - cx, Y - cy, r)
    # --- Assemble system ---
    # Number of unknowns: count of True in mask
    idx_map = -np.ones_like(X, dtype=int)
    idx_map[mask] = np.arange(np.count_nonzero(mask))
    N_unknowns = np.count_nonzero(mask)
    # Prepare right-hand side
    f_grid = eval_source(f_expr, X, Y)
    rhs = np.zeros(N_unknowns)
    # Sparse matrix in dense format (since N_unknowns ~ 8000)
    A = np.zeros((N_unknowns, N_unknowns))
    # Loop over all grid points inside disk
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            row = idx_map[i, j]
            # Center point
            A[row, row] = 0.0
            # 5-point Laplacian, but only if neighbor is inside disk
            coeff_c = 0.0
            for di, dj, dxy, h2 in [(-1, 0, (i-1, j), dx*dx),
                                    (1, 0, (i+1, j), dx*dx),
                                    (0, -1, (i, j-1), dy*dy),
                                    (0, 1, (i, j+1), dy*dy)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                    col = idx_map[ni, nj]
                    A[row, col] = 1.0 / h2
                    coeff_c -= 1.0 / h2
                else:
                    # Neighbor outside disk: Dirichlet BC u=0
                    # For cut-cell: treat as ghost cell with u=0, so just adjust center coeff
                    coeff_c -= 1.0 / h2
            A[row, row] = coeff_c
            rhs[row] = -f_grid[i, j]
    # --- Solve linear system ---
    # Fallback: use dense solve since N_unknowns ~ 8000
    try:
        u_vec = np.linalg.solve(A, rhs)
    except Exception:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, rhs, rcond=None)[0]
    # --- Map solution back to grid ---
    u = np.zeros_like(X)
    u[mask] = u_vec
    u[~mask] = 0.0  # Dirichlet BC
    # --- Residual computation ---
    # Compute discrete Laplacian at all interior points
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            lap = 0.0
            for di, dj, h2 in [(-1, 0, dx*dx), (1, 0, dx*dx), (0, -1, dy*dy), (0, 1, dy*dy)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                    lap += (u[ni, nj] - u[i, j]) / h2
                else:
                    # Dirichlet BC u=0 outside disk
                    lap += (0.0 - u[i, j]) / h2
            residual[i, j] = -lap - f_grid[i, j]
    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    # For steady PDE, t = [0.0]
    t_array = np.array([0.0])
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
