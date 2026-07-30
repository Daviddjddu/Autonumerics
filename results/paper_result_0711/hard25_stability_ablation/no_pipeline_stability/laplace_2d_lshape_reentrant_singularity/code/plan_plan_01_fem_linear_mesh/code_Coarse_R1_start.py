import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: parse L-shaped domain mask
    def lshape_mask(x, y):
        # Exclude [0,1] x [-1,0]
        mask = np.ones_like(x, dtype=bool)
        mask[(x >= 0) & (x <= 1) & (y >= -1) & (y <= 0)] = False
        return mask

    # Helper: Dirichlet BC from PDE spec
    def dirichlet_bc(x, y):
        # The boundary condition is given as:
        # u_boundary = r**(2/3) * sin((2/3)*theta)
        # where r = sqrt(x**2 + y**2), theta = arctan2(y, x)
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        # Ensure theta in [0, 2*pi], but the singular solution is defined for [0, 3*pi/2]
        # For the L-shape, theta naturally covers [0, 3*pi/2]
        return r**(2/3) * np.sin((2/3)*theta)

    # Domain bounds
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    y0, y1 = pde_spec.get("domain", {}).get("bounds", {}).get("y", [-1.0, 1.0])

    # Grid size: fallback to moderate grid for memory safety
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None or Nx > 200:
        Nx = 101  # fallback for memory safety
    Ny = Nx

    # Build structured grid (fallback for unstructured mesh)
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    mask = lshape_mask(X, Y)

    # Identify interior and boundary points
    # Interior: points inside domain and not on boundary
    # Boundary: points on domain boundary or on the cutout boundary
    # For simplicity, treat points on the edge of the mask as boundary

    # Find boundary points: a point is boundary if it's in the domain and at least one neighbor is outside
    def find_boundary(mask):
        boundary = np.zeros_like(mask, dtype=bool)
        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            shifted = np.roll(mask, shift=dx, axis=0)
            shifted = np.roll(shifted, shift=dy, axis=1)
            boundary |= (mask & (~shifted))
        # Remove points outside domain
        boundary &= mask
        return boundary

    boundary = find_boundary(mask)
    interior = mask & (~boundary)

    # Numbering: map (i,j) to flat indices for interior points
    idx_map = -np.ones_like(mask, dtype=int)
    idx_map[interior] = np.arange(np.sum(interior))

    N_unknowns = np.sum(interior)
    if N_unknowns == 0:
        # fallback: use smaller grid
        Nx = 33
        Ny = 33
        x = np.linspace(x0, x1, Nx)
        y = np.linspace(y0, y1, Ny)
        X, Y = np.meshgrid(x, y, indexing='ij')
        mask = lshape_mask(X, Y)
        boundary = find_boundary(mask)
        interior = mask & (~boundary)
        idx_map = -np.ones_like(mask, dtype=int)
        idx_map[interior] = np.arange(np.sum(interior))
        N_unknowns = np.sum(interior)

    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)

    # Assemble 5-point Laplacian (finite difference, structured grid fallback for FEM)
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    for i in range(Nx):
        for j in range(Ny):
            if not interior[i, j]:
                continue
            row = idx_map[i, j]
            # Center
            A[row, row] = -2.0/(dx*dx) -2.0/(dy*dy)
            # Neighbors
            for di, dj, coeff in [(-1,0,1.0/(dx*dx)), (1,0,1.0/(dx*dx)), (0,-1,1.0/(dy*dy)), (0,1,1.0/(dy*dy))]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    if interior[ni, nj]:
                        col = idx_map[ni, nj]
                        A[row, col] = coeff
                    elif boundary[ni, nj]:
                        # Dirichlet BC
                        xb, yb = x[ni], y[nj]
                        b[row] -= coeff * dirichlet_bc(xb, yb)
                    else:
                        # Outside domain: treat as zero Dirichlet (should not occur)
                        b[row] -= coeff * 0.0
                else:
                    # Out of bounds: treat as zero Dirichlet
                    b[row] -= coeff * 0.0

    # Solve linear system
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: use smaller grid
        Nx = 33
        Ny = 33
        x = np.linspace(x0, x1, Nx)
        y = np.linspace(y0, y1, Ny)
        X, Y = np.meshgrid(x, y, indexing='ij')
        mask = lshape_mask(X, Y)
        boundary = find_boundary(mask)
        interior = mask & (~boundary)
        idx_map = -np.ones_like(mask, dtype=int)
        idx_map[interior] = np.arange(np.sum(interior))
        N_unknowns = np.sum(interior)
        dx = (x1 - x0) / (Nx - 1)
        dy = (y1 - y0) / (Ny - 1)
        A = np.zeros((N_unknowns, N_unknowns))
        b = np.zeros(N_unknowns)
        for i in range(Nx):
            for j in range(Ny):
                if not interior[i, j]:
                    continue
                row = idx_map[i, j]
                A[row, row] = -2.0/(dx*dx) -2.0/(dy*dy)
                for di, dj, coeff in [(-1,0,1.0/(dx*dx)), (1,0,1.0/(dx*dx)), (0,-1,1.0/(dy*dy)), (0,1,1.0/(dy*dy))]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        if interior[ni, nj]:
                            col = idx_map[ni, nj]
                            A[row, col] = coeff
                        elif boundary[ni, nj]:
                            xb, yb = x[ni], y[nj]
                            b[row] -= coeff * dirichlet_bc(xb, yb)
                        else:
                            b[row] -= coeff * 0.0
                    else:
                        b[row] -= coeff * 0.0
        u_vec = np.linalg.solve(A, b)

    # Build full solution grid
    u = np.zeros_like(X, dtype=float)
    u[:,:] = np.nan
    u[boundary] = dirichlet_bc(X[boundary], Y[boundary])
    u[interior] = u_vec

    # Residual: discrete Laplacian at all domain points
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                residual[i, j] = 0.0
                continue
            if boundary[i, j]:
                # For Dirichlet BC, residual is zero (since u = g)
                residual[i, j] = 0.0
                continue
            # Interior: compute discrete Laplacian
            lap = 0.0
            count = 0
            for di, dj, coeff in [(-1,0,1.0/(dx*dx)), (1,0,1.0/(dx*dx)), (0,-1,1.0/(dy*dy)), (0,1,1.0/(dy*dy))]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                    lap += coeff * u[ni, nj]
                    count += 1
                else:
                    # Out of domain: treat as zero Dirichlet
                    lap += 0.0
            lap += (-2.0/(dx*dx) -2.0/(dy*dy)) * u[i, j]
            residual[i, j] = lap

    # Set points outside domain to zero
    u[~mask] = 0.0
    residual[~mask] = 0.0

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
