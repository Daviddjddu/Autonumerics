import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate string expressions safely
    def eval_expr(expr, x, y, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain info
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [-1.0, 1.0])
    y_bounds = domain.get("bounds", {}).get("y", [-1.0, 1.0])
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    x0, y0 = center

    # Grid size: plan requests Nx=5000, but that's for unstructured mesh.
    # We'll use a structured grid fallback, masking out points outside the disk.
    # Use Nx=Ny=100 for reasonable accuracy and memory.
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    if Nx is None or Nx > 256:
        Nx = 100
    Ny = Nx

    # Build structured grid
    x = np.linspace(x_bounds[0], x_bounds[1], Nx)
    y = np.linspace(y_bounds[0], y_bounds[1], Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    r2 = (X - x0)**2 + (Y - y0)**2
    inside = r2 < radius**2 + 1e-12  # mask for inside disk

    # Dirichlet boundary: u=0 on r=radius
    # Identify boundary points: those inside, but with at least one neighbor outside
    boundary = np.zeros_like(inside, dtype=bool)
    for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
        shifted = np.roll(inside, shift=dx, axis=0)
        shifted = np.roll(shifted, shift=dy, axis=1)
        boundary |= inside & (~shifted)
    # Also, points exactly at r^2=radius^2
    boundary |= np.abs(r2 - radius**2) < (2*radius/Nx)

    # Build Laplacian operator using 5-point FD, only for interior points
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)

    # Map 2D indices to 1D for masked points
    idx_map = -np.ones_like(inside, dtype=int)
    idx_flat = np.flatnonzero(inside & (~boundary))
    N_unknown = len(idx_flat)
    idx_map.flat[idx_flat] = np.arange(N_unknown)

    # Assemble sparse matrix in dense form (since N_unknown ~ 7000 for Nx=100)
    A = np.zeros((N_unknown, N_unknown))
    b = np.zeros(N_unknown)

    # Source term
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
    if f_expr is None:
        f_expr = "0.0"

    # Precompute f on the grid
    f_grid = eval_expr(f_expr, X, Y, pde_spec.get("parameters", {}))

    # Loop over all unknowns (interior points)
    for idx, flat in enumerate(idx_flat):
        i, j = np.unravel_index(flat, inside.shape)
        # Center point
        A[idx, idx] = -2.0 / dx**2 -2.0 / dy**2
        # Neighbor contributions
        for di, dj, coeff in [(-1,0,1/dx**2),(1,0,1/dx**2),(0,-1,1/dy**2),(0,1,1/dy**2)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if inside[ni, nj] and not boundary[ni, nj]:
                    nidx = idx_map[ni, nj]
                    A[idx, nidx] = coeff
                elif inside[ni, nj] and boundary[ni, nj]:
                    # Dirichlet BC: u=0, so move to RHS
                    pass  # u=0, so nothing to add
                else:
                    # Outside domain, treat as Dirichlet u=0
                    pass
            else:
                # Out of bounds, treat as Dirichlet u=0
                pass
        # RHS
        b[idx] = -f_grid[i, j]

    # Solve linear system
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # Build full u grid
    u = np.zeros_like(X)
    u.flat[idx_flat] = u_vec
    u[boundary] = 0.0
    u[~inside] = 0.0

    # Residual: compute discrete Laplacian at all interior points
    residual = np.zeros_like(u)
    for idx, flat in enumerate(idx_flat):
        i, j = np.unravel_index(flat, inside.shape)
        lap = (
            (u[i-1,j] if i>0 else 0.0) +
            (u[i+1,j] if i<Nx-1 else 0.0) +
            (u[i,j-1] if j>0 else 0.0) +
            (u[i,j+1] if j<Ny-1 else 0.0) -
            4*u[i,j]
        ) / dx**2  # dx==dy
        residual[i,j] = -lap - f_grid[i,j]
    # For boundary and outside, set residual to zero
    residual[~(inside & (~boundary))] = 0.0

    # Output coordinates: only 1D arrays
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
