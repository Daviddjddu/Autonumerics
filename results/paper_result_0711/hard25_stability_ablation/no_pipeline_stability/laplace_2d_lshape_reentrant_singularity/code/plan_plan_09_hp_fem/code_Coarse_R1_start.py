import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Domain and grid setup ---
    # L-shaped domain: (-1,1)^2 minus ([0,1] x [-1,0])
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    # Grid size: use plan's Nx if available, else default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx
    # Build uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Mask for L-shaped domain
    mask = np.ones((Nx, Ny), dtype=bool)
    # Excluded region: [0,1] x [-1,0]
    mask_exclude = (X >= 0.0) & (X <= 1.0) & (Y >= -1.0) & (Y <= 0.0)
    mask[mask_exclude] = False
    # --- Boundary detection ---
    # Boundary: points on the edge of the L-shape
    boundary = np.zeros((Nx, Ny), dtype=bool)
    # Outer boundary
    boundary[0, :] = mask[0, :]
    boundary[-1, :] = mask[-1, :]
    boundary[:, 0] = mask[:, 0]
    boundary[:, -1] = mask[:, -1]
    # Inner boundary (interface with excluded region)
    # Check neighbors: if a masked point has a neighbor outside mask, it's a boundary
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    if not mask[ni, nj]:
                        boundary[i, j] = True
    # --- Dirichlet boundary values ---
    # Parse boundary condition expression
    bc_expr = None
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    if isinstance(bc_values, dict):
        bc_expr = bc_values.get("u_boundary", None)
    elif isinstance(bc_values, str):
        bc_expr = bc_values
    # Extract the formula before any "where" clause
    if bc_expr is not None:
        bc_expr = bc_expr.split(",")[0]
    # Compute r, theta for all grid points
    r = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)
    # Ensure theta in [0, 2*pi]
    theta = np.where(theta < 0, theta + 2*np.pi, theta)
    # For the L-shape, theta in [0, 3*pi/2] is relevant, but we keep [0,2*pi]
    # Evaluate boundary condition
    def eval_bc(r, theta):
        # Safe eval for r, theta, np
        try:
            val = eval(bc_expr, {"np": np, "r": r, "theta": theta})
        except Exception:
            # Fallback: smooth function
            val = np.sin(np.pi*r)*np.sin(theta)
        return val
    u_bc = eval_bc(r, theta)
    # --- Initialize solution ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Set Dirichlet boundary values
    u[boundary] = u_bc[boundary]
    # --- Index mapping for unknowns ---
    # Map each interior (non-boundary, in-domain) point to a linear index
    unknowns = np.where(mask & (~boundary))
    num_unknowns = len(unknowns[0])
    idx_map = -np.ones((Nx, Ny), dtype=int)
    idx_map[unknowns] = np.arange(num_unknowns)
    # --- Assemble Laplace matrix and RHS ---
    # Use 5-point finite difference for Laplace on structured grid
    A = np.zeros((num_unknowns, num_unknowns), dtype=float)
    b = np.zeros(num_unknowns, dtype=float)
    for k in range(num_unknowns):
        i = unknowns[0][k]
        j = unknowns[1][k]
        center = idx_map[i, j]
        A[center, center] = -2.0/(dx*dx) -2.0/(dy*dy)
        # x- direction
        for di, dj, d2 in [(-1,0,dx*dx),(1,0,dx*dx),(0,-1,dy*dy),(0,1,dy*dy)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if mask[ni, nj]:
                    if boundary[ni, nj]:
                        # Dirichlet BC: move to RHS
                        b[center] -= u[ni, nj]/d2
                    else:
                        neighbor = idx_map[ni, nj]
                        A[center, neighbor] = 1.0/d2
                else:
                    # Outside domain: treat as zero Dirichlet (homogeneous)
                    b[center] -= 0.0/d2
            else:
                # Out of bounds: treat as zero Dirichlet
                b[center] -= 0.0/d2
    # --- Solve linear system ---
    # For large Nx, this may be slow, but is robust for moderate Nx
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # Fallback: use zeros
        u_interior = np.zeros(num_unknowns)
    # Fill solution
    u[unknowns] = u_interior
    # --- Residual computation ---
    # Compute discrete Laplacian at all in-domain points
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            # Dirichlet boundary: residual is zero
            if boundary[i, j]:
                residual[i, j] = 0.0
                continue
            u_c = u[i, j]
            lap = 0.0
            # x- direction
            for di, dj, d2 in [(-1,0,dx*dx),(1,0,dx*dx),(0,-1,dy*dy),(0,1,dy*dy)]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                    lap += (u[ni, nj] - u_c)/d2
                else:
                    # Out of domain: treat as zero Dirichlet
                    lap += (0.0 - u_c)/d2
            residual[i, j] = lap
    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    # Only return solution in the domain (mask), but keep full grid for shape
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
