import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def make_grid(Nx, Ny, x_bounds, y_bounds):
        x = np.linspace(x_bounds[0], x_bounds[1], Nx)
        y = np.linspace(y_bounds[0], y_bounds[1], Ny)
        return x, y

    def make_obstacle_mask(x, y, center, radius):
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
        return dist < radius

    def get_seed_mask(x, y, seed_loc, seed_radius=0.5e-2):
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
        mask = dist <= seed_radius
        if not np.any(mask):
            idx = np.unravel_index(np.argmin(dist), dist.shape)
            mask = np.zeros_like(dist, dtype=bool)
            mask[idx] = True
        return mask

    def eikonal_update(u, i, j, dx, dy, mask_valid):
        # Robust first-order upwind update (Godunov)
        Nx, Ny = u.shape
        ux_list = []
        if i > 0 and mask_valid[i-1, j]:
            ux_list.append(u[i-1, j])
        if i < Nx-1 and mask_valid[i+1, j]:
            ux_list.append(u[i+1, j])
        if len(ux_list) == 0:
            ux = np.inf
        else:
            ux = min(ux_list)
        uy_list = []
        if j > 0 and mask_valid[i, j-1]:
            uy_list.append(u[i, j-1])
        if j < Ny-1 and mask_valid[i, j+1]:
            uy_list.append(u[i, j+1])
        if len(uy_list) == 0:
            uy = np.inf
        else:
            uy = min(uy_list)
        # Godunov update for |grad u| = 1
        a = dx
        b = dy
        vals = sorted([ux, uy])
        u1, u2 = vals
        if np.isinf(u1):
            if np.isinf(u2):
                return u[i, j]
            else:
                return u2 + b
        if np.isinf(u2):
            return u1 + a
        # Solve (u - ux)^2/a^2 + (u - uy)^2/b^2 = 1
        aa = 1.0 / a**2
        bb = 1.0 / b**2
        S = aa + bb
        discr = (aa*u1 + bb*u2)**2 - S*(aa*u1**2 + bb*u2**2 - 1.0)
        if discr < 0:
            # fallback to upwind
            return min(u1 + a, u2 + b)
        tmp = (aa*u1 + bb*u2 + np.sqrt(discr)) / S
        if tmp >= max(u1, u2):
            return tmp
        else:
            return min(u1 + a, u2 + b)

    def compute_residual(u, dx, dy, mask_valid, mask_obstacle, mask_seed):
        grad_x = np.zeros_like(u)
        grad_y = np.zeros_like(u)
        # Upwind differences
        grad_x[1:, :] = np.maximum(u[1:, :] - u[:-1, :], 0) / dx
        grad_x[:-1, :] = np.maximum(u[:-1, :] - u[1:, :], 0) / dx
        grad_y[:, 1:] = np.maximum(u[:, 1:] - u[:, :-1], 0) / dy
        grad_y[:, :-1] = np.maximum(u[:, :-1] - u[:, 1:], 0) / dy
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        residual = grad_mag - 1.0
        residual[~mask_valid] = 0.0
        residual[mask_seed] = 0.0
        return residual

    # --- Parse parameters ---
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    x_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    y_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])
    x, y = make_grid(Nx, Ny, x_bounds, y_bounds)
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Obstacle mask
    obs = pde_spec.get('domain', {}).get('exclusions', [])
    mask_obstacle = np.zeros((Nx, Ny), dtype=bool)
    for exclusion in obs:
        if exclusion.get('type') == 'disk':
            center = exclusion.get('center', [0.5, 0.5])
            radius = exclusion.get('radius', 0.15)
            mask_obstacle |= make_obstacle_mask(x, y, center, radius)
    mask_valid = ~mask_obstacle

    # Seed (Dirichlet) mask
    seed_info = pde_spec.get('boundary_conditions', {}).get('values', {}).get('Dirichlet_seed', {})
    seed_loc = seed_info.get('location', [0.1, 0.1])
    mask_seed = get_seed_mask(x, y, seed_loc, seed_radius=2*max(dx, dy))
    mask_valid[mask_seed] = True  # seed is always valid

    # Outer boundary mask (state-constraint: do not update outside)
    mask_outer = np.zeros((Nx, Ny), dtype=bool)
    mask_outer[0, :] = True
    mask_outer[-1, :] = True
    mask_outer[:, 0] = True
    mask_outer[:, -1] = True

    # --- Initialization ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[mask_seed] = 0.0

    # --- Fast Marching Method (robust fallback for static Eikonal) ---
    # This is more robust than explicit ENO/FSM for coarse grids and obstacles.
    # We use a simple heapless approach for moderate grid sizes.
    known = np.zeros((Nx, Ny), dtype=bool)
    known[mask_seed] = True
    trial = np.zeros((Nx, Ny), dtype=bool)
    trial_neighbors = []

    # Initialize trial set: neighbors of seed
    for i in range(Nx):
        for j in range(Ny):
            if mask_seed[i, j]:
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        if mask_valid[ni, nj] and (not known[ni, nj]) and (not mask_obstacle[ni, nj]):
                            trial[ni, nj] = True

    # Set initial trial values
    for i in range(Nx):
        for j in range(Ny):
            if trial[i, j]:
                u[i, j] = eikonal_update(u, i, j, dx, dy, mask_valid)

    while np.any(trial):
        # Find trial point with minimal u
        trial_indices = np.argwhere(trial)
        if trial_indices.shape[0] == 0:
            break
        min_idx = None
        min_val = np.inf
        for idx in trial_indices:
            i, j = idx
            if u[i, j] < min_val:
                min_val = u[i, j]
                min_idx = (i, j)
        if min_idx is None:
            break
        i, j = min_idx
        known[i, j] = True
        trial[i, j] = False
        # Update neighbors
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if mask_valid[ni, nj] and (not known[ni, nj]) and (not mask_obstacle[ni, nj]):
                    old_val = u[ni, nj]
                    new_val = eikonal_update(u, ni, nj, dx, dy, mask_valid)
                    if new_val < old_val:
                        u[ni, nj] = new_val
                    trial[ni, nj] = True

    # Set obstacle points to NaN for visualization (not used in residual)
    u[mask_obstacle] = np.nan

    # --- Residual computation ---
    residual = compute_residual(u, dx, dy, mask_valid, mask_obstacle, mask_seed)
    residual[mask_obstacle] = 0.0
    residual[mask_seed] = 0.0

    # --- Output assembly ---
    coords = {'x': x, 'y': y}
    t_array = np.array([0.0])  # steady problem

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