import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Domain and grid setup ---
    # Extract domain bounds
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    y_min, y_max = pde_spec.get("domain", {}).get("bounds", {}).get("y", [-1.0, 1.0])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", Nx)
    if Ny is None:
        Ny = Nx
    # For memory safety, cap Nx, Ny at 512 if absurdly large
    Nx = int(min(Nx, 512))
    Ny = int(min(Ny, 512))
    # Grid coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Slit mask ---
    # The slit is the line segment {(x,0): 0 <= x < 1}
    # We'll mask out grid points that are on y=0 and 0 <= x < 1
    slit_tol = 1e-12
    slit_mask = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1)
    # The computational domain mask: True if inside domain (not on slit)
    domain_mask = ~slit_mask

    # --- Dirichlet boundary conditions ---
    # Outer boundary: all edges of the square
    # Slit: both sides Dirichlet u=0
    # The outer boundary value is given as a function of (x, y)
    # We'll use the provided expression for the outer boundary
    def boundary_value(x, y):
        # r = sqrt(x^2 + y^2), theta = atan2(y, x) in [0, 2pi)
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        return r**0.5 * np.sin(theta / 2)

    # --- Build Dirichlet mask and values ---
    dirichlet_mask = np.zeros((Nx, Ny), dtype=bool)
    dirichlet_value = np.zeros((Nx, Ny), dtype=float)
    # Outer boundary
    dirichlet_mask[0, :] = True
    dirichlet_mask[-1, :] = True
    dirichlet_mask[:, 0] = True
    dirichlet_mask[:, -1] = True
    # Set values on outer boundary
    dirichlet_value[0, :] = boundary_value(x[0], y)
    dirichlet_value[-1, :] = boundary_value(x[-1], y)
    dirichlet_value[:, 0] = boundary_value(x, y[0])
    dirichlet_value[:, -1] = boundary_value(x, y[-1])
    # Slit: y==0, 0 <= x < 1
    slit_j = np.argmin(np.abs(y))  # index of y closest to 0
    slit_i_start = np.searchsorted(x, 0.0, side='left')
    slit_i_end = np.searchsorted(x, 1.0, side='left')
    # Upper side (y=0+): set Dirichlet u=0
    if 0 <= slit_j < Ny:
        dirichlet_mask[slit_i_start:slit_i_end, slit_j] = True
        dirichlet_value[slit_i_start:slit_i_end, slit_j] = 0.0
    # Lower side (y=0-): set Dirichlet u=0 (redundant for grid, but included for completeness)
    # (On a grid, y=0+ and y=0- are the same, so this is covered above.)

    # Remove slit points from domain
    domain_mask[dirichlet_mask] = False  # Dirichlet points are not updated in the system

    # --- Assemble finite difference Laplacian ---
    # We'll use a 5-point stencil, skipping masked-out points (slit and Dirichlet)
    # For simplicity, flatten the 2D grid and build a mapping from (i,j) to unknown index
    idx_map = -np.ones((Nx, Ny), dtype=int)
    unknown_indices = np.where(domain_mask)
    N_unknown = len(unknown_indices[0])
    idx_map[unknown_indices] = np.arange(N_unknown)

    # Build sparse system in dense form (since N_unknown is moderate)
    A = np.zeros((N_unknown, N_unknown), dtype=float)
    b = np.zeros(N_unknown, dtype=float)

    for idx, (i, j) in enumerate(zip(*unknown_indices)):
        # Center point
        A[idx, idx] = -2.0 / dx**2 -2.0 / dy**2
        # x+1
        if i+1 < Nx:
            if domain_mask[i+1, j]:
                A[idx, idx_map[i+1, j]] = 1.0 / dx**2
            elif dirichlet_mask[i+1, j]:
                b[idx] -= dirichlet_value[i+1, j] / dx**2
        # x-1
        if i-1 >= 0:
            if domain_mask[i-1, j]:
                A[idx, idx_map[i-1, j]] = 1.0 / dx**2
            elif dirichlet_mask[i-1, j]:
                b[idx] -= dirichlet_value[i-1, j] / dx**2
        # y+1
        if j+1 < Ny:
            if domain_mask[i, j+1]:
                A[idx, idx_map[i, j+1]] = 1.0 / dy**2
            elif dirichlet_mask[i, j+1]:
                b[idx] -= dirichlet_value[i, j+1] / dy**2
        # y-1
        if j-1 >= 0:
            if domain_mask[i, j-1]:
                A[idx, idx_map[i, j-1]] = 1.0 / dy**2
            elif dirichlet_mask[i, j-1]:
                b[idx] -= dirichlet_value[i, j-1] / dy**2
        # No source term (homogeneous Poisson)

    # --- Solve the linear system ---
    # For large N_unknown, this may be slow, but for Nx,Ny <= 512 it's feasible
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use np.linalg.lstsq if singular (should not happen)
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Build full u grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[dirichlet_mask] = dirichlet_value[dirichlet_mask]
    u[unknown_indices] = u_vec

    # --- Residual computation ---
    # Compute discrete Laplacian at all points (including Dirichlet and slit)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not domain_mask[i, j]:
                continue  # skip slit and Dirichlet points
            lap = 0.0
            center = u[i, j]
            # x+1
            if i+1 < Nx:
                lap += (u[i+1, j] - center) / dx**2
            # x-1
            if i-1 >= 0:
                lap += (u[i-1, j] - center) / dx**2
            # y+1
            if j+1 < Ny:
                lap += (u[i, j+1] - center) / dy**2
            # y-1
            if j-1 >= 0:
                lap += (u[i, j-1] - center) / dy**2
            residual[i, j] = lap
    # For Dirichlet and slit points, set residual to zero
    residual[~domain_mask] = 0.0

    # --- Output time array ---
    t = np.array([0.0])

    # --- Sanitize output ---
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
        "t": t,
        "residual": residual
    }
