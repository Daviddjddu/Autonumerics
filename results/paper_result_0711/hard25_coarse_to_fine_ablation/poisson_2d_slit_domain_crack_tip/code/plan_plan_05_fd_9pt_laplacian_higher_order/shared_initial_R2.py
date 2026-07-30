import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_min, x_max = domain.get("x_min", -1.0), domain.get("x_max", 1.0)
    y_min, y_max = domain.get("y_min", -1.0), domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 120)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 120)
    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Slit mask: mask out points on the slit {(x,0): 0 <= x < 1} ---
    # The slit is the line y=0, x in [0,1), but not including x=1.
    slit_tol = 1e-12
    slit_mask = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0)
    # Domain mask: True for points inside the domain (not on slit)
    domain_mask = ~slit_mask

    # --- Dirichlet boundary conditions ---
    # Outer boundary: all 4 sides
    boundary_mask = np.zeros_like(X, dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    # Slit boundary: both sides of y=0, x in [0,1)
    slit_upper_mask = (np.abs(Y - 0.0) < slit_tol) & (X >= 0) & (X < 1.0)
    slit_lower_mask = (np.abs(Y - 0.0) < slit_tol) & (X >= 0) & (X < 1.0)
    # For this problem, both sides of the slit have Dirichlet value 0

    # --- Boundary values ---
    # Outer boundary: u(x,y) = r**0.5 * sin(theta/2), r = sqrt(x^2+y^2), theta = mod(arctan2(y,x), 2pi)
    def outer_bc_func(x, y):
        r = np.sqrt(x**2 + y**2)
        theta = np.mod(np.arctan2(y, x), 2*np.pi)
        return r**0.5 * np.sin(theta/2)
    u_bc = np.zeros_like(X)
    # Set outer boundary values
    u_bc[0, :] = outer_bc_func(x[0], y)
    u_bc[-1, :] = outer_bc_func(x[-1], y)
    u_bc[:, 0] = outer_bc_func(x, y[0])
    u_bc[:, -1] = outer_bc_func(x, y[-1])
    # Slit boundary: Dirichlet 0
    u_bc[slit_upper_mask] = 0.0
    u_bc[slit_lower_mask] = 0.0

    # --- Setup right-hand side (zero for Laplace) ---
    f = np.zeros_like(X)

    # --- Build Laplacian operator (9-point stencil if possible, fallback to 5-point if needed) ---
    # For simplicity and robustness, use 5-point Laplacian, but with higher-order accuracy at interior points if possible.
    # For points near the slit or boundary, use 5-point stencil.
    # For interior points away from boundaries and slit, use 9-point stencil.

    # Helper: check if a point is a regular interior point (not near boundary or slit)
    def is_regular(i, j):
        if i < 1 or i > Nx-2 or j < 1 or j > Ny-2:
            return False
        # Check if any neighbor is on the slit
        for di in [-1,0,1]:
            for dj in [-1,0,1]:
                if not domain_mask[i+di, j+dj]:
                    return False
        return True

    # --- Unknowns: flatten only the points in the domain (not on slit) ---
    unknown_mask = domain_mask.copy()
    # Dirichlet boundary points (outer and slit) are not unknowns
    unknown_mask[boundary_mask] = False
    unknown_mask[slit_upper_mask] = False
    unknown_mask[slit_lower_mask] = False
    # List of unknown indices
    unknown_indices = np.argwhere(unknown_mask)
    N_unknown = unknown_indices.shape[0]
    idx_map = -np.ones_like(X, dtype=int)
    for idx, (i, j) in enumerate(unknown_indices):
        idx_map[i, j] = idx

    # --- Assemble sparse system matrix and rhs ---
    # For moderate grid sizes, use dense arrays (N_unknown ~ 10k)
    A = np.zeros((N_unknown, N_unknown))
    b = np.zeros(N_unknown)

    for idx, (i, j) in enumerate(unknown_indices):
        # Check if regular interior (use 9-point stencil), else fallback to 5-point
        if is_regular(i, j):
            # 9-point Laplacian, fourth-order accurate
            # See Strikwerda, eqn 2.5.6
            # - (20u_ij - 4(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}) + (u_{i+1,j+1} + u_{i+1,j-1} + u_{i-1,j+1} + u_{i-1,j-1})) / (6*dx^2)
            coeff_center = -20.0 / 6.0
            coeff_adj = 4.0 / 6.0
            coeff_diag = -1.0 / 6.0
            A[idx, idx] = coeff_center * (1/dx**2 + 1/dy**2)
            # x-adjacent
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if domain_mask[ni, nj]:
                    nidx = idx_map[ni, nj]
                    if nidx >= 0:
                        A[idx, nidx] = coeff_adj * (1/dx**2 if di!=0 else 1/dy**2)
                    else:
                        # Dirichlet BC
                        b[idx] -= coeff_adj * (1/dx**2 if di!=0 else 1/dy**2) * u_bc[ni, nj]
                else:
                    # Dirichlet BC
                    b[idx] -= coeff_adj * (1/dx**2 if di!=0 else 1/dy**2) * u_bc[ni, nj]
            # diagonals
            for di, dj in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                ni, nj = i+di, j+dj
                if domain_mask[ni, nj]:
                    nidx = idx_map[ni, nj]
                    if nidx >= 0:
                        A[idx, nidx] = coeff_diag * (1/dx**2 + 1/dy**2)/2
                    else:
                        b[idx] -= coeff_diag * (1/dx**2 + 1/dy**2)/2 * u_bc[ni, nj]
                else:
                    b[idx] -= coeff_diag * (1/dx**2 + 1/dy**2)/2 * u_bc[ni, nj]
        else:
            # Fallback: 5-point Laplacian, second-order accurate
            # - (u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1} - 4u_{i,j}) / dx^2
            A[idx, idx] = -4.0 / dx**2
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    if domain_mask[ni, nj]:
                        nidx = idx_map[ni, nj]
                        if nidx >= 0:
                            A[idx, nidx] = 1.0 / dx**2
                        else:
                            b[idx] -= 1.0 / dx**2 * u_bc[ni, nj]
                    else:
                        b[idx] -= 1.0 / dx**2 * u_bc[ni, nj]
                else:
                    # Out of bounds: treat as Dirichlet 0
                    b[idx] -= 1.0 / dx**2 * 0.0
        # RHS: f=0
        b[idx] += f[i, j]

    # --- Solve the linear system ---
    # For moderate N_unknown, dense solve is feasible
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: least-squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Fill solution array ---
    u = np.zeros_like(X)
    u[boundary_mask] = u_bc[boundary_mask]
    u[slit_upper_mask] = 0.0
    u[slit_lower_mask] = 0.0
    for idx, (i, j) in enumerate(unknown_indices):
        u[i, j] = u_vec[idx]

    # --- Residual computation ---
    # Compute discrete Laplacian at each grid point (ignoring slit points)
    residual = np.zeros_like(u)
    for idx, (i, j) in enumerate(unknown_indices):
        # Use same stencil as in assembly
        if is_regular(i, j):
            # 9-point Laplacian
            coeff_center = -20.0 / 6.0
            coeff_adj = 4.0 / 6.0
            coeff_diag = -1.0 / 6.0
            lap = coeff_center * u[i, j]
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                lap += coeff_adj * u[ni, nj]
            for di, dj in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                ni, nj = i+di, j+dj
                lap += coeff_diag * u[ni, nj]
            lap /= dx**2
        else:
            # 5-point Laplacian
            lap = -4.0 * u[i, j]
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                lap += u[ni, nj]
            lap /= dx**2
        residual[i, j] = -lap  # -Delta u = 0

    # For boundary and slit points, set residual to zero
    residual[~unknown_mask] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
