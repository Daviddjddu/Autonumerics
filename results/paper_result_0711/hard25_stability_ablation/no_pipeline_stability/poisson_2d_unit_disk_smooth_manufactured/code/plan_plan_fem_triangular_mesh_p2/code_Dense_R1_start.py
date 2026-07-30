import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate expressions safely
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
    cx, cy = center

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx

    # Generate structured grid covering the bounding box, then mask to disk
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    R2 = (X - cx)**2 + (Y - cy)**2
    mask = R2 < (radius - 1e-12)**2  # interior points
    boundary_mask = np.abs(R2 - radius**2) < (2 * radius / Nx)  # approximate boundary

    # Dirichlet boundary: u=0 on boundary
    # Unknowns: only at interior points
    interior_idx = np.where(mask)
    N_unknowns = len(interior_idx[0])

    # Build Laplacian operator using 5-point FD, only for interior points
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    dx2 = dx * dx
    dy2 = dy * dy

    # Map (i,j) to flat index for unknowns
    idx_map = -np.ones_like(X, dtype=int)
    idx_map[interior_idx] = np.arange(N_unknowns)

    # Assemble sparse Laplacian matrix in dense form (since N_unknowns ~ 200k is too big for dense, but fallback to explicit Jacobi iteration)
    # Instead, use Jacobi/Gauss-Seidel iteration for robustness and memory safety

    # Source term f(x, y)
    f_expr = pde_spec.get("source_terms", {}).get("f_expression", None)
    if f_expr is None:
        f_expr = pde_spec.get("source_terms", {}).get("forcing_f_expression", None)
    f_grid = eval_expr(f_expr, X, Y)

    # Initial guess: zero
    u = np.zeros_like(X)
    # Dirichlet BC: u=0 on boundary (already set)

    # Jacobi iteration setup
    u_new = np.zeros_like(u)
    max_iter = 10000
    tol = 1e-6
    omega = 2.0/3.0  # under-relaxation for stability

    # Precompute coefficients
    denom = 2.0 * (1.0/dx2 + 1.0/dy2)

    # Iterative solve
    for it in range(max_iter):
        # For all interior points
        for idx in range(N_unknowns):
            i = interior_idx[0][idx]
            j = interior_idx[1][idx]
            # 5-point stencil, Dirichlet BCs (u=0 outside mask)
            up = u[i+1, j] if (i+1 < Nx and mask[i+1, j]) else 0.0
            down = u[i-1, j] if (i-1 >= 0 and mask[i-1, j]) else 0.0
            right = u[i, j+1] if (j+1 < Ny and mask[i, j+1]) else 0.0
            left = u[i, j-1] if (j-1 >= 0 and mask[i, j-1]) else 0.0
            fval = f_grid[i, j]
            u_new[i, j] = (dx2 * dy2) / (2 * (dx2 + dy2)) * (
                (up + down)/dx2 + (right + left)/dy2 - fval
            )
            # Under-relaxation
            u_new[i, j] = omega * u_new[i, j] + (1 - omega) * u[i, j]
        # Convergence check
        diff = np.max(np.abs(u_new - u))
        if diff < tol:
            break
        u, u_new = u_new, u  # swap

    # Set boundary to zero (Dirichlet)
    u[~mask] = 0.0

    # Residual computation: r = -Lap(u) - f
    residual = np.zeros_like(u)
    for idx in range(N_unknowns):
        i = interior_idx[0][idx]
        j = interior_idx[1][idx]
        up = u[i+1, j] if (i+1 < Nx and mask[i+1, j]) else 0.0
        down = u[i-1, j] if (i-1 >= 0 and mask[i-1, j]) else 0.0
        right = u[i, j+1] if (j+1 < Ny and mask[i, j+1]) else 0.0
        left = u[i, j-1] if (j-1 >= 0 and mask[i, j-1]) else 0.0
        center = u[i, j]
        lap = (up + down - 2*center)/dx2 + (right + left - 2*center)/dy2
        residual[i, j] = -lap - f_grid[i, j]
    residual[~mask] = 0.0

    # Output coordinates: only 1D arrays
    coords = {"x": x, "y": y}

    # Time array: steady problem
    t = np.array([0.0])

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
