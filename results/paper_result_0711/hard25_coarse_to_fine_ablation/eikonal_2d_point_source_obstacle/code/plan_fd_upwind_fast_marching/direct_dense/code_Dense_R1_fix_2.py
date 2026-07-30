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
        mask = dist >= radius  # True: valid, False: inside obstacle
        return mask

    def get_seed_mask(x, y, seed_loc, seed_radius=0.5e-2):
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
        mask = dist <= seed_radius
        return mask

    def neighbors(i, j, Nx, Ny):
        nbs = []
        if i > 0: nbs.append((i-1, j))
        if i < Nx-1: nbs.append((i+1, j))
        if j > 0: nbs.append((i, j-1))
        if j < Ny-1: nbs.append((i, j+1))
        return nbs

    def fast_marching(u, mask, seed_mask, dx, dy):
        Nx, Ny = u.shape
        status = np.zeros_like(u, dtype=np.int8)
        status[~mask] = -1  # obstacle
        status[seed_mask] = 2  # accepted
        u[~mask] = np.inf
        u[seed_mask] = 0.0

        import heapq
        heap = []

        # Initialize trial set: neighbors of seed
        for idx in zip(*np.where(seed_mask)):
            i, j = idx
            for ni, nj in neighbors(i, j, Nx, Ny):
                if mask[ni, nj] and status[ni, nj] == 0:
                    u_new = solve_eikonal_point(u, status, ni, nj, dx, dy)
                    u[ni, nj] = u_new
                    status[ni, nj] = 1
                    heapq.heappush(heap, (u_new, ni, nj))

        while heap:
            u_val, i, j = heapq.heappop(heap)
            if status[i, j] == 2:
                continue
            status[i, j] = 2  # Accept this point

            for ni, nj in neighbors(i, j, Nx, Ny):
                if not mask[ni, nj]:
                    continue
                if status[ni, nj] == 2:
                    continue
                u_new = solve_eikonal_point(u, status, ni, nj, dx, dy)
                if status[ni, nj] == 0:
                    u[ni, nj] = u_new
                    status[ni, nj] = 1
                    heapq.heappush(heap, (u_new, ni, nj))
                elif status[ni, nj] == 1:
                    if u_new < u[ni, nj]:
                        u[ni, nj] = u_new
                        heapq.heappush(heap, (u_new, ni, nj))
        return u

    def solve_eikonal_point(u, status, i, j, dx, dy):
        Nx, Ny = u.shape
        ux_list = []
        uy_list = []
        # x-direction
        if i > 0 and status[i-1, j] == 2:
            ux_list.append(u[i-1, j])
        if i < Nx-1 and status[i+1, j] == 2:
            ux_list.append(u[i+1, j])
        # y-direction
        if j > 0 and status[i, j-1] == 2:
            uy_list.append(u[i, j-1])
        if j < Ny-1 and status[i, j+1] == 2:
            uy_list.append(u[i, j+1])
        if not ux_list and not uy_list:
            return np.inf  # No accepted neighbors

        # Use upwind formula (quadratic)
        ux = min(ux_list) if ux_list else np.inf
        uy = min(uy_list) if uy_list else np.inf

        # Solve (u - ux)^2/dx^2 + (u - uy)^2/dy^2 = 1
        a = 0.0
        b = 0.0
        c = -1.0
        if ux < np.inf:
            a += 1.0 / dx**2
            b -= ux / dx**2
            c += ux**2 / dx**2
        if uy < np.inf:
            a += 1.0 / dy**2
            b -= uy / dy**2
            c += uy**2 / dy**2
        if a == 0.0:
            return np.inf
        disc = b**2 - a*c
        if disc < 0 or np.isnan(disc):
            # Only one neighbor, fallback to 1st order
            vals = []
            if ux < np.inf:
                vals.append(ux + dx)
            if uy < np.inf:
                vals.append(uy + dy)
            return min(vals)
        else:
            u_new = (-b + np.sqrt(disc)) / a
            # Clamp to max(ux, uy) to ensure causality
            min_val = max(ux, uy)
            if u_new < min_val:
                u_new = min_val
            return u_new

    def compute_residual(u, mask, dx, dy):
        Nx, Ny = u.shape
        grad_u_x = np.zeros_like(u)
        grad_u_y = np.zeros_like(u)
        # Use upwind differences
        # For each point, take the minimum forward/backward difference with accepted neighbors
        # For boundary points, use one-sided difference
        # Only compute for valid (mask) points
        # For points inside obstacle, set residual to 0

        # x-direction
        grad_u_x[1:-1, :] = np.minimum(
            np.abs(u[1:-1, :] - u[:-2, :]) / dx,
            np.abs(u[2:, :] - u[1:-1, :]) / dx
        )
        grad_u_x[0, :] = np.abs(u[1, :] - u[0, :]) / dx
        grad_u_x[-1, :] = np.abs(u[-1, :] - u[-2, :]) / dx
        # y-direction
        grad_u_y[:, 1:-1] = np.minimum(
            np.abs(u[:, 1:-1] - u[:, :-2]) / dy,
            np.abs(u[:, 2:] - u[:, 1:-1]) / dy
        )
        grad_u_y[:, 0] = np.abs(u[:, 1] - u[:, 0]) / dy
        grad_u_y[:, -1] = np.abs(u[:, -1] - u[:, -2]) / dy

        residual = np.sqrt(grad_u_x**2 + grad_u_y**2) - 1.0
        residual[~mask] = 0.0
        # For points with inf u (unreachable), set residual to 0
        residual[~np.isfinite(u)] = 0.0
        return residual

    # --- Extract parameters ---
    Nx = plan.get('spatial_discretization', {}).get('Nx', 200)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 200)
    x_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    y_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])
    x, y = make_grid(Nx, Ny, x_bounds, y_bounds)
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)

    # Obstacle mask
    obstacle = pde_spec.get('domain', {}).get('excluded_region', {})
    if obstacle.get('type', '') == 'disk':
        center = obstacle.get('center', [0.5, 0.5])
        radius = obstacle.get('radius', 0.15)
        mask = make_obstacle_mask(x, y, center, radius)
    else:
        mask = np.ones((Nx, Ny), dtype=bool)

    # Seed point
    seed_info = pde_spec.get('boundary_conditions', {}).get('values', {}).get('Dirichlet_seed', {})
    seed_loc = seed_info.get('location', [0.1, 0.1])
    # Use a small ball around the seed point (radius = 2*dx)
    seed_mask = get_seed_mask(x, y, seed_loc, seed_radius=2*max(dx, dy))
    # Ensure at least one seed point is present
    if not np.any(seed_mask):
        # Find closest grid point
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
        idx = np.unravel_index(np.argmin(dist), dist.shape)
        seed_mask = np.zeros((Nx, Ny), dtype=bool)
        seed_mask[idx] = True

    # Ensure seed is not inside obstacle
    seed_mask = np.logical_and(seed_mask, mask)
    if not np.any(seed_mask):
        # If seed is inside obstacle, move to nearest valid grid point
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
        dist[~mask] = np.inf
        idx = np.unravel_index(np.argmin(dist), dist.shape)
        seed_mask = np.zeros((Nx, Ny), dtype=bool)
        seed_mask[idx] = True

    # Initialize u
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[seed_mask] = 0.0

    # Fast Marching Method
    u = fast_marching(u, mask, seed_mask, dx, dy)

    # Residual computation
    residual = compute_residual(u, mask, dx, dy)

    # Output
    coords = {'x': x, 'y': y}
    t_array = np.array([0.0])  # Static problem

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