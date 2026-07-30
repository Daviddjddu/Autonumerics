import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate Dirichlet BC function on boundary
    def eval_boundary_func(x, y):
        # r = sqrt(x^2 + y^2), theta = arctan2(y, x)
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        # Ensure theta in [0, 3*pi/2]
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        theta = np.where(theta > 3 * np.pi / 2, 3 * np.pi / 2, theta)
        # Dirichlet BC: u = r^{2/3} * sin(2/3 * theta)
        return r**(2/3) * np.sin((2/3) * theta)

    # 1. Domain and grid
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Use a structured grid, mask out the excluded region
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Mask for L-shaped domain: exclude [0,1] x [-1,0]
    mask = np.ones_like(X, dtype=bool)
    mask[(X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0)] = False

    # 2. Assemble Laplace operator with Dirichlet BCs on L-shaped domain
    # Fallback: Use 5-point finite difference on structured grid, mask out excluded region
    # (since pure FEM with unstructured mesh is not feasible in numpy)
    # Unknowns: indices where mask==True
    idx_map = -np.ones_like(X, dtype=int)
    idx_flat = np.flatnonzero(mask)
    idx_map.flat[idx_flat] = np.arange(len(idx_flat))
    N_unknowns = len(idx_flat)

    # Build sparse Laplacian matrix in dense form (since N_unknowns ~ 1600 for Nx=40)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)

    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            idx = idx_map[i, j]
            # Check if boundary
            is_boundary = False
            # On physical boundary
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                is_boundary = True
            # On internal boundary (edge of excluded region)
            # If any neighbor is outside the domain
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                    is_boundary = True
            if is_boundary:
                # Dirichlet BC
                A[idx, idx] = 1.0
                b[idx] = eval_boundary_func(x[i], y[j])
            else:
                # Interior point: 5-point Laplacian
                A[idx, idx] = -2.0/dx**2 -2.0/dy**2
                # x-direction neighbors
                for di, dj, d2 in [(-1,0,dx**2),(1,0,dx**2),(0,-1,dy**2),(0,1,dy**2)]:
                    ni, nj = i+di, j+dj
                    nidx = idx_map[ni, nj]
                    if di != 0:
                        A[idx, nidx] += 1.0/dx**2
                    else:
                        A[idx, nidx] += 1.0/dy**2

    # 3. Solve linear system
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: least squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # 4. Map solution back to full grid
    u = np.zeros_like(X, dtype=float)
    u.flat[idx_flat] = u_vec
    u[~mask] = np.nan  # Mark excluded region as nan

    # 5. Residual computation
    # Compute discrete Laplacian at each interior point (masked)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                residual[i, j] = np.nan
                continue
            # Boundary: residual is zero (since Dirichlet enforced)
            is_boundary = False
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                is_boundary = True
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                    is_boundary = True
            if is_boundary:
                residual[i, j] = 0.0
            else:
                # 5-point Laplacian
                lap = (
                    (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2 +
                    (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
                )
                residual[i, j] = -lap  # -Delta u = 0

    # 6. Output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
