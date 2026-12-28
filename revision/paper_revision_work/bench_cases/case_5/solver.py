import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 128))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 128))
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    r = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)
    # Annulus mask: 0.5 < r < 1.0
    mask = (r > 0.5) & (r < 1.0)
    # --- PDE coefficients ---
    lam = 900.0  # from -Δu - 900u = 0
    # --- Boundary conditions ---
    # Dirichlet on r=0.5 and r=1
    def bc_r05(theta):
        return -0.19401825782012266 * np.cos(3 * theta)
    def bc_r1(theta):
        return 0.129211228759725 * np.cos(3 * theta)
    # --- Build Laplacian operator (9-point stencil) ---
    # For simplicity and robustness, use a 5-point Laplacian for interior, but implement a 9-point stencil for higher order if feasible.
    # 9-point stencil weights for Laplacian on uniform grid:
    # Center: -20/(6*dx^2)
    # Axial neighbors: 4/(6*dx^2)
    # Diagonal neighbors: 1/(6*dx^2)
    # But for simplicity, use the standard 5-point Laplacian for boundary-adjacent points.
    # We'll build the system matrix A and right-hand side b for the unknowns inside the annulus.
    # --- Map grid points to unknown indices ---
    idx_map = -np.ones_like(X, dtype=int)
    idx_flat = np.flatnonzero(mask)
    N_unknown = idx_flat.size
    idx_map_flat = np.zeros_like(idx_map, dtype=int)
    idx_map.flat[idx_flat] = np.arange(N_unknown)
    # --- Build sparse system ---
    # We'll use dense arrays since N_unknown ~ 10k is manageable.
    A = np.zeros((N_unknown, N_unknown), dtype=float)
    b = np.zeros(N_unknown, dtype=float)
    # Helper for neighbor offsets
    neighbor_offsets = [
        (0, 0),  # center
        (1, 0), (-1, 0), (0, 1), (0, -1),  # axial
        (1, 1), (1, -1), (-1, 1), (-1, -1)  # diagonal
    ]
    # 9-point stencil weights (Strikwerda, Table 2.1, for Laplacian)
    # For uniform grid, Laplacian at (i,j):
    # (1/6)[4*(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}) + (u_{i+1,j+1} + u_{i+1,j-1} + u_{i-1,j+1} + u_{i-1,j-1}) - 20*u_{i,j}]/(dx^2)
    weights = np.array([
        -20.0,  # center
        4.0, 4.0, 4.0, 4.0,  # axial
        1.0, 1.0, 1.0, 1.0   # diagonal
    ]) / 6.0
    # For each unknown grid point, build row of A and b
    for flat_idx in range(N_unknown):
        i, j = np.unravel_index(idx_flat[flat_idx], X.shape)
        row = np.zeros(N_unknown, dtype=float)
        rhs = 0.0
        for k, (di, dj) in enumerate(neighbor_offsets):
            ni, nj = i + di, j + dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if mask[ni, nj]:
                    col = idx_map[ni, nj]
                    row[col] += weights[k] / dx**2
                else:
                    # Neighbor is outside annulus: Dirichlet BC if on boundary, else ignore
                    r_nb = np.sqrt(x[ni]**2 + y[nj]**2)
                    theta_nb = np.arctan2(y[nj], x[ni])
                    # Check if on r=0.5 or r=1.0 (within half a grid spacing)
                    if np.abs(r_nb - 0.5) < 1.5*dx:
                        u_bc = bc_r05(theta_nb)
                        rhs -= weights[k] / dx**2 * u_bc
                    elif np.abs(r_nb - 1.0) < 1.5*dx:
                        u_bc = bc_r1(theta_nb)
                        rhs -= weights[k] / dx**2 * u_bc
                    else:
                        # Outside domain, treat as zero Dirichlet for safety
                        rhs -= weights[k] / dx**2 * 0.0
            else:
                # Out of bounds, treat as zero Dirichlet
                rhs -= weights[k] / dx**2 * 0.0
        # Add -900*u term
        row[flat_idx] -= lam
        # Assemble row
        A[flat_idx, :] = row
        b[flat_idx] = rhs
    # --- Solve linear system ---
    # Fallback to np.linalg.solve (dense) since N_unknown ~ 10k is manageable
    try:
        u_flat = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # If singular, fallback to least squares
        u_flat = np.linalg.lstsq(A, b, rcond=None)[0]
    # --- Fill solution array ---
    u = np.zeros_like(X, dtype=float)
    u.flat[idx_flat] = u_flat
    # Set boundary values explicitly
    # r=0.5 boundary
    r05_mask = (np.abs(r - 0.5) < 1.5*dx)
    u[r05_mask] = bc_r05(theta[r05_mask])
    # r=1.0 boundary
    r1_mask = (np.abs(r - 1.0) < 1.5*dx)
    u[r1_mask] = bc_r1(theta[r1_mask])
    # --- Compute residual ---
    # For all points in the annulus, compute discrete residual
    residual = np.zeros_like(u)
    for flat_idx in range(N_unknown):
        i, j = np.unravel_index(idx_flat[flat_idx], X.shape)
        lap = 0.0
        for k, (di, dj) in enumerate(neighbor_offsets):
            ni, nj = i + di, j + dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                lap += weights[k] * u[ni, nj]
        lap = lap / dx**2
        residual[i, j] = -lap - lam * u[i, j]
    # For points outside the annulus, set to zero
    residual[~mask] = 0.0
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