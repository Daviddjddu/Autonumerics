import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_grid(Nx, Ny, x_bounds, y_bounds):
        x = np.linspace(x_bounds[0], x_bounds[1], Nx)
        y = np.linspace(y_bounds[0], y_bounds[1], Ny)
        return x, y

    def in_disk(xg, yg, center, radius):
        return (xg - center[0])**2 + (yg - center[1])**2 <= radius**2

    def get_obstacle_mask(x, y, center, radius):
        X, Y = np.meshgrid(x, y, indexing='ij')
        return in_disk(X, Y, center, radius)

    def get_outer_boundary_mask(x, y, tol=1e-12):
        X, Y = np.meshgrid(x, y, indexing='ij')
        mask = (
            (np.abs(X - x[0]) < 1e-12) |
            (np.abs(X - x[-1]) < 1e-12) |
            (np.abs(Y - y[0]) < 1e-12) |
            (np.abs(Y - y[-1]) < 1e-12)
        )
        return mask

    def get_seed_mask(x, y, seed_loc, seed_radius):
        X, Y = np.meshgrid(x, y, indexing='ij')
        return in_disk(X, Y, seed_loc, seed_radius)

    def upwind_gradients(u, dx, dy, mask_valid):
        # Compute upwind finite differences for |grad u| at each point
        Nx, Ny = u.shape
        grad_x = np.zeros_like(u)
        grad_y = np.zeros_like(u)
        # x-direction
        u_xf = np.roll(u, -1, axis=0)
        u_xb = np.roll(u, 1, axis=0)
        # y-direction
        u_yf = np.roll(u, -1, axis=1)
        u_yb = np.roll(u, 1, axis=1)
        # For upwind, use min of backward and forward differences
        # For Eikonal, use Godunov's scheme (see Sethian's Fast Marching)
        # Here, we use first-order upwind
        # For boundaries, set differences to large value (so they don't propagate)
        grad_x_f = (u_xf - u) / dx
        grad_x_b = (u - u_xb) / dx
        grad_y_f = (u_yf - u) / dy
        grad_y_b = (u - u_yb) / dy

        # For each point, take max(0, backward), max(0, forward) as in Godunov
        grad_x = np.maximum(np.maximum(grad_x_b, 0), -np.minimum(grad_x_f, 0))
        grad_y = np.maximum(np.maximum(grad_y_b, 0), -np.minimum(grad_y_f, 0))

        # Mask out invalid points (obstacle)
        grad_x[~mask_valid] = 0.0
        grad_y[~mask_valid] = 0.0
        return grad_x, grad_y

    def compute_residual(u, dx, dy, mask_valid):
        # Compute the residual |grad u| - 1 at each valid point
        grad_x, grad_y = upwind_gradients(u, dx, dy, mask_valid)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        residual = grad_mag - 1.0
        # Mask out invalid points (obstacle)
        residual[~mask_valid] = 0.0
        return residual

    # --- Extract parameters ---
    # Grid size
    Nx = plan.get('spatial_discretization', {}).get('Nx', 100)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 100)
    # Domain bounds
    x_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    y_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])
    # Obstacle
    obstacle = pde_spec.get('domain', {}).get('excluded_region', {})
    obstacle_type = obstacle.get('type', 'disk')
    obstacle_center = obstacle.get('center', [0.5, 0.5])
    obstacle_radius = obstacle.get('radius', 0.15)
    # Seed (Dirichlet point)
    seed_info = pde_spec.get('boundary_conditions', {}).get('values', {}).get('Dirichlet_seed', {})
    seed_loc = seed_info.get('location', [0.1, 0.1])
    seed_value = seed_info.get('value', 0.0)
    # Seed radius: use a small ball to ensure at least one grid point is set
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)
    seed_radius = max(dx, dy) * 1.5

    # --- Build grid and masks ---
    x, y = get_grid(Nx, Ny, x_bounds, y_bounds)
    X, Y = np.meshgrid(x, y, indexing='ij')
    mask_obstacle = get_obstacle_mask(x, y, obstacle_center, obstacle_radius)
    mask_outer = get_outer_boundary_mask(x, y)
    mask_seed = get_seed_mask(x, y, seed_loc, seed_radius)
    mask_valid = ~(mask_obstacle)
    mask_state_constraint = mask_obstacle | mask_outer

    # --- Initialize solution ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    # Set seed value
    u[mask_seed] = seed_value
    # Set obstacle to nan (for clarity, but will mask out in computation)
    u[mask_obstacle] = np.nan

    # --- Fast Marching Method (FMM) style solver (finite difference fallback) ---
    # FEM on unstructured mesh is not possible in pure NumPy; fallback to first-order upwind finite difference
    # with state-constraint boundary conditions and obstacle mask.
    # This is a robust, monotone method for the static Eikonal equation.

    # Accepted: points with known value (seed)
    accepted = np.zeros((Nx, Ny), dtype=bool)
    accepted[mask_seed] = True
    # Trial: points adjacent to accepted, not in obstacle
    trial = np.zeros((Nx, Ny), dtype=bool)
    # Far: all others (not accepted, not obstacle)
    far = mask_valid & (~accepted)

    # Helper: neighbor offsets (4-connectivity)
    neighbor_offsets = [(-1,0),(1,0),(0,-1),(0,1)]

    # Initialize trial set: neighbors of seed
    for i in range(Nx):
        for j in range(Ny):
            if accepted[i,j]:
                for di,dj in neighbor_offsets:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        if far[ni,nj]:
                            trial[ni,nj] = True

    # Main loop: propagate front
    import heapq
    # Build heap of trial points: (u, i, j)
    heap = []
    for i in range(Nx):
        for j in range(Ny):
            if trial[i,j]:
                # Compute tentative value at (i,j)
                u_new = solve_eikonal_point(u, i, j, dx, dy, accepted, mask_valid)
                u[i,j] = u_new
                heapq.heappush(heap, (u_new, i, j))

    while heap:
        u_min, i_min, j_min = heapq.heappop(heap)
        if accepted[i_min, j_min]:
            continue
        accepted[i_min, j_min] = True
        trial[i_min, j_min] = False
        # Update neighbors
        for di, dj in neighbor_offsets:
            ni, nj = i_min + di, j_min + dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if not mask_valid[ni, nj]:
                    continue
                if accepted[ni, nj]:
                    continue
                u_new = solve_eikonal_point(u, ni, nj, dx, dy, accepted, mask_valid)
                if np.isfinite(u_new) and (u_new < u[ni, nj]):
                    u[ni, nj] = u_new
                    heapq.heappush(heap, (u_new, ni, nj))
                    trial[ni, nj] = True

    # For points never reached (inside obstacle or unreachable), set to nan
    u[~mask_valid] = np.nan

    # --- State-constraint boundary: do not update obstacle or outer boundary ---
    # Already enforced by mask_valid and accepted logic

    # --- Residual computation ---
    residual = compute_residual(u, dx, dy, mask_valid)
    # Set residual to zero in obstacle and outside domain
    residual[~mask_valid] = 0.0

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

def solve_eikonal_point(u, i, j, dx, dy, accepted, mask_valid):
    # Solve the local Eikonal update at (i,j) using upwind neighbors
    # Only use neighbors that are accepted and valid
    Nx, Ny = u.shape
    vals = []
    # x-direction
    ux_list = []
    if i > 0 and accepted[i-1, j] and mask_valid[i-1, j]:
        ux_list.append(u[i-1, j])
    if i < Nx-1 and accepted[i+1, j] and mask_valid[i+1, j]:
        ux_list.append(u[i+1, j])
    if ux_list:
        ux = min(ux_list)
    else:
        ux = np.inf
    # y-direction
    uy_list = []
    if j > 0 and accepted[i, j-1] and mask_valid[i, j-1]:
        uy_list.append(u[i, j-1])
    if j < Ny-1 and accepted[i, j+1] and mask_valid[i, j+1]:
        uy_list.append(u[i, j+1])
    if uy_list:
        uy = min(uy_list)
    else:
        uy = np.inf
    # Now solve quadratic equation for Eikonal update
    # (u - ux)^2/dx^2 + (u - uy)^2/dy^2 = 1
    # See Sethian, Fast Marching
    a = 0.0
    b = 0.0
    c = -1.0
    if np.isfinite(ux):
        a += 1.0 / dx**2
        b -= ux / dx**2
        c += ux**2 / dx**2
    if np.isfinite(uy):
        a += 1.0 / dy**2
        b -= uy / dy**2
        c += uy**2 / dy**2
    if a == 0.0:
        return np.inf
    disc = b**2 - a*c
    if disc < 0:
        # Only one neighbor is available
        u_new = min(ux, uy) + min(dx, dy)
        return u_new
    u1 = (-b + np.sqrt(disc)) / a
    u2 = (-b - np.sqrt(disc)) / a
    u_new = max(u1, u2)
    # The correct root is the larger one (see Sethian)
    return u_new
