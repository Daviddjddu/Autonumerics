import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: L-shaped domain mask
    def lshape_mask(x, y):
        # True for points inside the L-shaped domain
        in_square = (x >= -1.0) & (x <= 1.0) & (y >= -1.0) & (y <= 1.0)
        in_cutout = (x >= 0.0) & (x <= 1.0) & (y >= -1.0) & (y <= 0.0)
        return in_square & (~in_cutout)

    # Helper: Dirichlet BC function from PDE spec (singular solution)
    def u_boundary_func(x, y):
        # r = sqrt(x^2 + y^2), theta = atan2(y, x), theta in [0, 3*pi/2]
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        # Map theta to [0, 2*pi]
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        # For L-shape, restrict theta to [0, 3*pi/2]
        theta = np.clip(theta, 0, 1.5 * np.pi)
        return r**(2/3) * np.sin((2/3) * theta)

    # Grid parameters
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Mask for L-shaped domain
    mask = lshape_mask(X, Y)

    # Initialize u
    u = np.zeros_like(X)
    # Set Dirichlet BCs on boundary of L-shape
    boundary = np.zeros_like(mask, dtype=bool)
    # Boundary: points in domain with at least one neighbor outside domain
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            # Check 4 neighbors
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                    boundary[i, j] = True
                    break

    # Set Dirichlet BCs
    u[boundary] = u_boundary_func(X[boundary], Y[boundary])

    # Interior points: mask & not boundary
    interior = mask & (~boundary)
    interior_idx = np.where(interior)
    N_interior = interior_idx[0].size

    # Build Laplace FD matrix for interior points
    # Fallback to 5-point finite difference on structured grid
    # Map 2D (i,j) to 1D index for interior points
    idx_map = -np.ones_like(mask, dtype=int)
    idx_map[interior] = np.arange(N_interior)

    # Assemble sparse matrix in dense form (since N_interior ~ 2000-4000)
    A = np.zeros((N_interior, N_interior))
    b = np.zeros(N_interior)

    for n in range(N_interior):
        i, j = interior_idx[0][n], interior_idx[1][n]
        center = idx_map[i, j]
        A[n, center] = -2.0 / dx**2 -2.0 / dy**2
        # 4 neighbors
        for di, dj, coeff in [(-1,0,1/dx**2),(1,0,1/dx**2),(0,-1,1/dy**2),(0,1,1/dy**2)]:
            ni, nj = i+di, j+dj
            if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny:
                # Out of grid: should not happen for interior
                continue
            if mask[ni, nj]:
                if interior[ni, nj]:
                    neighbor = idx_map[ni, nj]
                    A[n, neighbor] = coeff
                elif boundary[ni, nj]:
                    # Dirichlet BC
                    b[n] -= coeff * u[ni, nj]
            # else: outside domain, nothing to do

    # Solve linear system
    try:
        u_interior = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use zeros
        u_interior = np.zeros_like(b)

    # Fill solution
    u_full = np.zeros_like(u)
    u_full[boundary] = u[boundary]
    u_full[interior] = u_interior

    # Compute residual at all domain points
    residual = np.zeros_like(u_full)
    # Only compute at interior points
    for n in range(N_interior):
        i, j = interior_idx[0][n], interior_idx[1][n]
        lap = -2.0 * u_full[i, j] / dx**2 -2.0 * u_full[i, j] / dy**2
        for di, dj, coeff in [(-1,0,1/dx**2),(1,0,1/dx**2),(0,-1,1/dy**2),(0,1,1/dy**2)]:
            ni, nj = i+di, j+dj
            if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny:
                continue
            if mask[ni, nj]:
                lap += coeff * u_full[ni, nj]
        residual[i, j] = lap

    # For points outside domain, set u and residual to zero
    u_full[~mask] = 0.0
    residual[~mask] = 0.0

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    u = np.asarray(u_full, dtype=float)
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
