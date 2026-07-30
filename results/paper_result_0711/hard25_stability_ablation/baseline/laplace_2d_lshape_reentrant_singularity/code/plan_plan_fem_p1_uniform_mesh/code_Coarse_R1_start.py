import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Parse domain and grid
    def get_grid_and_mask():
        bounds = pde_spec.get("domain", {}).get("bounds", {})
        x0, x1 = bounds.get("x", [-1.0, 1.0])
        y0, y1 = bounds.get("y", [-1.0, 1.0])
        Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
        x = np.linspace(x0, x1, Nx)
        y = np.linspace(y0, y1, Ny)
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Mask for L-shaped domain: exclude [0,1] x [-1,0]
        mask = np.ones_like(X, dtype=bool)
        mask[(X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0)] = False
        return x, y, X, Y, mask

    # Helper: Dirichlet BC from boundary expression
    def eval_boundary_u(x, y):
        # The boundary condition is given as r**(2/3)*sin((2/3)*theta)
        # where r = sqrt(x**2 + y**2), theta = arctan2(y, x)
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        # Clamp theta to [0, 3*pi/2] as in the spec
        theta = np.where(theta < 0, theta + 2*np.pi, theta)
        theta = np.clip(theta, 0, 3*np.pi/2)
        u_b = r**(2/3) * np.sin((2/3)*theta)
        return u_b

    # Helper: Find boundary mask and set Dirichlet BCs
    def get_boundary_mask(mask):
        # A boundary point is in the domain, but at least one neighbor is not
        bmask = np.zeros_like(mask, dtype=bool)
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            shifted = np.roll(mask, shift=(di,dj), axis=(0,1))
            # For edges, rolled values may wrap; set to False at edges
            if di == -1:
                shifted[0,:] = False
            if di == 1:
                shifted[-1,:] = False
            if dj == -1:
                shifted[:,0] = False
            if dj == 1:
                shifted[:,-1] = False
            bmask |= mask & (~shifted)
        return bmask

    # Helper: Laplacian with Dirichlet BCs on masked domain
    def laplace_matrix(mask, dx, dy):
        # Build a sparse-like Laplacian operator for the masked domain
        # Returns: (N_pts, N_pts) matrix, and mapping from (i,j) to flat idx
        idx_map = -np.ones_like(mask, dtype=int)
        idx_flat = np.flatnonzero(mask)
        idx_map.flat[idx_flat] = np.arange(idx_flat.size)
        N = idx_flat.size
        A = np.zeros((N, N))
        # 5-point stencil, Dirichlet BCs
        for flat_idx, (i, j) in enumerate(zip(*np.where(mask))):
            center = flat_idx
            diag = 0.0
            # x-
            if i > 0 and mask[i-1, j]:
                A[center, idx_map[i-1, j]] = 1.0/dx**2
                diag -= 1.0/dx**2
            else:
                diag -= 0.0  # Dirichlet BC handled in rhs
            # x+
            if i < mask.shape[0]-1 and mask[i+1, j]:
                A[center, idx_map[i+1, j]] = 1.0/dx**2
                diag -= 1.0/dx**2
            else:
                diag -= 0.0
            # y-
            if j > 0 and mask[i, j-1]:
                A[center, idx_map[i, j-1]] = 1.0/dy**2
                diag -= 1.0/dy**2
            else:
                diag -= 0.0
            # y+
            if j < mask.shape[1]-1 and mask[i, j+1]:
                A[center, idx_map[i, j+1]] = 1.0/dy**2
                diag -= 1.0/dy**2
            else:
                diag -= 0.0
            A[center, center] = -diag
        return A, idx_map, idx_flat

    # Main routine
    x, y, X, Y, mask = get_grid_and_mask()
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    Nx, Ny = len(x), len(y)

    # Identify boundary points
    boundary_mask = get_boundary_mask(mask)
    # Dirichlet BC values at boundary
    u_boundary = np.zeros_like(X)
    u_boundary[boundary_mask] = eval_boundary_u(X[boundary_mask], Y[boundary_mask])

    # Build Laplacian matrix for interior points
    A, idx_map, idx_flat = laplace_matrix(mask, dx, dy)
    N = idx_flat.size

    # Build right-hand side (zero, except for Dirichlet BCs at boundary neighbors)
    b = np.zeros(N)
    for flat_idx, (i, j) in enumerate(zip(*np.where(mask))):
        rhs = 0.0
        # x-
        if i > 0 and not mask[i-1, j]:
            rhs += u_boundary[i-1, j]/dx**2
        # x+
        if i < Nx-1 and not mask[i+1, j]:
            rhs += u_boundary[i+1, j]/dx**2
        # y-
        if j > 0 and not mask[i, j-1]:
            rhs += u_boundary[i, j-1]/dy**2
        # y+
        if j < Ny-1 and not mask[i, j+1]:
            rhs += u_boundary[i, j+1]/dy**2
        b[flat_idx] = rhs

    # Solve linear system
    # For moderate N (Nx=80, Ny=80, ~4800 unknowns), dense solve is feasible
    try:
        u_interior = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: regularize diagonal if singular
        A = A + 1e-12*np.eye(N)
        u_interior = np.linalg.solve(A, b)

    # Assemble full solution
    u = np.zeros_like(X)
    u.flat[idx_flat] = u_interior
    u[boundary_mask] = u_boundary[boundary_mask]
    u[~mask] = 0.0  # Outside domain

    # Residual: compute discrete Laplacian at all interior points
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            lap = 0.0
            cnt = 0
            # x-
            if i > 0 and mask[i-1, j]:
                lap += (u[i-1, j] - u[i, j])/dx**2
                cnt += 1
            # x+
            if i < Nx-1 and mask[i+1, j]:
                lap += (u[i+1, j] - u[i, j])/dx**2
                cnt += 1
            # y-
            if j > 0 and mask[i, j-1]:
                lap += (u[i, j-1] - u[i, j])/dy**2
                cnt += 1
            # y+
            if j < Ny-1 and mask[i, j+1]:
                lap += (u[i, j+1] - u[i, j])/dy**2
                cnt += 1
            residual[i, j] = lap
    residual[~mask] = 0.0

    # Output time array for steady problem
    t = np.array([0.0])

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
