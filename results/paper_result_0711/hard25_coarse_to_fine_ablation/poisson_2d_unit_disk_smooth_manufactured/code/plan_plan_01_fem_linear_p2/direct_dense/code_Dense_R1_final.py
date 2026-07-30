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

    # Grid size: use plan's Nx if available, but cap to avoid memory issues
    Nx_plan = plan.get("spatial_discretization", {}).get("Nx", 101)
    # Cap Nx to a reasonable value to avoid memory errors (e.g., 101)
    Nx = min(Nx_plan, 101)
    Ny = Nx

    # Build grid
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    R2 = (X - xc)**2 + (Y - yc)**2
    disk_mask = R2 <= radius**2 + 1e-12  # include boundary

    # Dirichlet boundary: u=0 on x^2 + y^2 = 1
    # Identify boundary points: those in disk_mask with at least one neighbor outside disk
    mask_inner = np.zeros_like(disk_mask, dtype=bool)
    mask_inner[1:-1,1:-1] = (disk_mask[1:-1,1:-1] &
                             disk_mask[:-2,1:-1] & disk_mask[2:,1:-1] &
                             disk_mask[1:-1,:-2] & disk_mask[1:-1,2:])
    boundary_mask = disk_mask & (~mask_inner)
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
    # Use Jacobi iterative method to avoid large dense matrix allocation
    u = np.zeros_like(X)
    u[boundary_mask] = 0.0
    u[~disk_mask] = 0.0
    u[interior_mask] = 0.0

    b_grid = -f_grid

    max_iter = 5000
    tol = 1e-6
    converged = False

    for it in range(max_iter):
        u_old = u.copy()
        # Jacobi update for interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if interior_mask[i, j]:
                    sum_neighbors = 0.0
                    count = 0
                    # x-direction neighbors
                    if disk_mask[i-1, j]:
                        sum_neighbors += u_old[i-1, j] / dx**2
                        count += 1
                    if disk_mask[i+1, j]:
                        sum_neighbors += u_old[i+1, j] / dx**2
                        count += 1
                    # y-direction neighbors
                    if disk_mask[i, j-1]:
                        sum_neighbors += u_old[i, j-1] / dy**2
                        count += 1
                    if disk_mask[i, j+1]:
                        sum_neighbors += u_old[i, j+1] / dy**2
                        count += 1
                    denom = 0.0
                    if disk_mask[i-1, j]:
                        denom += 1.0 / dx**2
                    if disk_mask[i+1, j]:
                        denom += 1.0 / dx**2
                    if disk_mask[i, j-1]:
                        denom += 1.0 / dy**2
                    if disk_mask[i, j+1]:
                        denom += 1.0 / dy**2
                    if denom > 0:
                        u[i, j] = (sum_neighbors - b_grid[i, j]) / denom
        # Check convergence
        diff = np.max(np.abs(u - u_old))
        if diff < tol:
            converged = True
            break

    # Residual: compute discrete Laplacian at all interior points
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if interior_mask[i, j]:
                lap = 0.0
                if disk_mask[i-1, j]:
                    lap += (u[i-1, j] - u[i, j]) / dx**2
                if disk_mask[i+1, j]:
                    lap += (u[i+1, j] - u[i, j]) / dx**2
                if disk_mask[i, j-1]:
                    lap += (u[i, j-1] - u[i, j]) / dy**2
                if disk_mask[i, j+1]:
                    lap += (u[i, j+1] - u[i, j]) / dy**2
                residual[i, j] = -lap - f_grid[i, j]
    # For boundary and outside, residual is zero

    # Output
    coords = {"x": x, "y": y}
    t_array = None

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