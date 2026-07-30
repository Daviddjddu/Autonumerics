import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    # Ensure at least 3x3 grid
    Nx = max(3, int(Nx))
    Ny = max(3, int(Ny))
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle mask ---
    exclusions = domain.get("exclusions", [])
    mask = np.ones((Nx, Ny), dtype=bool)
    for exc in exclusions:
        if exc.get("type") == "disk":
            cx, cy = exc.get("center", [0.5, 0.5])
            r = exc.get("radius", 0.15)
            mask_disk = ((X - cx)**2 + (Y - cy)**2) >= r**2
            mask &= mask_disk
    # Mask is True where computation is allowed

    # --- Seed/Dirichlet condition ---
    seed = pde_spec.get("boundary_conditions", {}).get("values", {}).get("Dirichlet_seed", {})
    seed_loc = seed.get("location", [0.1, 0.1])
    seed_val = seed.get("value", 0.0)
    # Find nearest grid point to seed
    dist_to_seed = (X - seed_loc[0])**2 + (Y - seed_loc[1])**2
    seed_idx = np.unravel_index(np.argmin(dist_to_seed), (Nx, Ny))
    # Optionally, set a small ball around the seed as zero
    seed_radius = 0.5 * min(dx, dy)
    seed_mask = dist_to_seed <= seed_radius**2

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf)
    u[seed_mask & mask] = seed_val

    # --- State-constraint boundaries: outer boundary and obstacle ---
    # Outer boundary: do not allow characteristics to exit (state-constraint)
    # This is handled by not updating outside the domain (no ghost points)
    # Obstacle: handled by mask

    # --- Fast Marching Method (FMM) on Cartesian grid ---
    # Fallback: Use standard upwind FMM on the masked grid
    # For simplicity, we use a heapless approach (slow for large grids but robust)
    # For each point, update using upwind neighbors if not yet accepted

    accepted = np.zeros((Nx, Ny), dtype=bool)
    accepted[seed_mask & mask] = True
    trial = np.zeros((Nx, Ny), dtype=bool)
    trial[seed_mask & mask] = False

    # Helper: get neighbor indices (4-connectivity)
    def neighbors(i, j):
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                yield ni, nj

    # Initialize trial set: neighbors of seed
    for i in range(Nx):
        for j in range(Ny):
            if accepted[i,j]:
                for ni, nj in neighbors(i,j):
                    if mask[ni, nj] and not accepted[ni, nj]:
                        trial[ni, nj] = True

    # FMM main loop
    while np.any(trial):
        # Find trial point with minimum u
        trial_idx = np.where(trial)
        trial_u = u[trial_idx]
        min_idx = np.argmin(trial_u)
        i, j = trial_idx[0][min_idx], trial_idx[1][min_idx]
        accepted[i, j] = True
        trial[i, j] = False
        # Update neighbors
        for ni, nj in neighbors(i, j):
            if not mask[ni, nj] or accepted[ni, nj]:
                continue
            # Upwind update: solve (max(Dx-, Dx+))^2 + (max(Dy-, Dy+))^2 = 1
            vals = []
            # x-direction
            ux_list = []
            if ni > 0 and accepted[ni-1, nj]:
                ux_list.append(u[ni-1, nj])
            if ni < Nx-1 and accepted[ni+1, nj]:
                ux_list.append(u[ni+1, nj])
            if ux_list:
                ux = min(ux_list)
            else:
                ux = np.inf
            # y-direction
            uy_list = []
            if nj > 0 and accepted[ni, nj-1]:
                uy_list.append(u[ni, nj-1])
            if nj < Ny-1 and accepted[ni, nj+1]:
                uy_list.append(u[ni, nj+1])
            if uy_list:
                uy = min(uy_list)
            else:
                uy = np.inf
            # Solve quadratic for upwind update
            a = 0
            b = 0
            c = -1
            if ux < np.inf:
                a += 1/dx**2
                b -= 2*ux/dx**2
                c += ux**2/dx**2
            if uy < np.inf:
                a += 1/dy**2
                b -= 2*uy/dy**2
                c += uy**2/dy**2
            if a == 0:
                continue  # no accepted neighbors
            disc = b**2 - 4*a*c
            if disc < 0:
                continue  # skip update
            sol = (-b + np.sqrt(disc)) / (2*a)
            # Only accept if greater than max(ux, uy)
            min_nb = max(ux if ux < np.inf else -np.inf, uy if uy < np.inf else -np.inf)
            if sol < min_nb:
                sol = min_nb + 1e-12
            if sol < u[ni, nj]:
                u[ni, nj] = sol
            trial[ni, nj] = True

    # Set u to np.inf inside the obstacle
    u[~mask] = np.inf

    # --- Residual computation ---
    # Compute |grad(u)| - 1 at each point (finite differences, upwind)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j] or np.isinf(u[i, j]):
                residual[i, j] = 0.0
                continue
            # Upwind differences
            dux = 0.0
            if i > 0:
                dux = max(u[i, j] - u[i-1, j], 0) / dx
            if i < Nx-1:
                dux = max(dux, u[i, j] - u[i+1, j], 0) / dx
            duy = 0.0
            if j > 0:
                duy = max(u[i, j] - u[i, j-1], 0) / dy
            if j < Ny-1:
                duy = max(duy, u[i, j] - u[i, j+1], 0) / dy
            grad_norm = np.sqrt(dux**2 + duy**2)
            residual[i, j] = grad_norm - 1.0

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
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
