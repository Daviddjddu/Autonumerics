import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain parameters ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None:
        Nx = 101
    if Ny is None:
        Ny = 101

    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    # If plan provides grid_spacing, use it to recompute Nx, Ny
    grid_spacing = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing", None)
    if grid_spacing is not None:
        dx = dy = float(grid_spacing)
        Nx = int(round((x_max - x_min) / dx)) + 1
        Ny = int(round((y_max - y_min) / dy)) + 1

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)

    # Meshgrid for geometry
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle mask ---
    # Exclude points inside disk B((0.5,0.5), 0.15)
    obstacle = pde_spec.get("domain", {}).get("exclusions", [])
    obstacle_mask = np.zeros((Nx, Ny), dtype=bool)
    for obs in obstacle:
        if obs.get("type") == "disk":
            cx, cy = obs.get("center", [0.5, 0.5])
            r = obs.get("radius", 0.15)
            obstacle_mask = obstacle_mask | ((X - cx)**2 + (Y - cy)**2 < r**2)

    # --- Seed (Dirichlet) point ---
    seed_loc = (0.1, 0.1)
    if "Dirichlet_seed" in pde_spec.get("boundary_conditions", {}).get("values", {}):
        seed_loc = tuple(pde_spec["boundary_conditions"]["values"]["Dirichlet_seed"]["location"])
    # Find nearest grid node to seed
    seed_ix = np.argmin(np.abs(x - seed_loc[0]))
    seed_iy = np.argmin(np.abs(y - seed_loc[1]))

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    # Set obstacle points to np.nan for clarity (will not update)
    u[obstacle_mask] = np.nan
    # Set seed point to 0
    u[seed_ix, seed_iy] = 0.0

    # --- State arrays for Fast Marching ---
    # 0: Far, 1: Narrow Band, 2: Accepted
    state = np.zeros((Nx, Ny), dtype=np.int8)
    state[obstacle_mask] = -1  # obstacle
    state[seed_ix, seed_iy] = 2  # Accepted

    # --- Helper: neighbor indices ---
    def neighbors(i, j):
        # 4-connectivity
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if not obstacle_mask[ni, nj]:
                    yield ni, nj

    # --- Fast Marching Method ---
    import heapq

    heap = []
    # Initialize Narrow Band: neighbors of seed
    for ni, nj in neighbors(seed_ix, seed_iy):
        if state[ni, nj] == 0:
            # Estimate tentative value using upwind (distance from seed)
            dx2 = (x[ni] - x[seed_ix])**2
            dy2 = (y[nj] - y[seed_iy])**2
            u[ni, nj] = np.sqrt(dx2 + dy2)
            heapq.heappush(heap, (u[ni, nj], ni, nj))
            state[ni, nj] = 1  # Narrow Band

    # Main loop
    while heap:
        val, i, j = heapq.heappop(heap)
        if state[i, j] == 2:
            continue  # Already accepted
        state[i, j] = 2  # Accept this node

        # Update neighbors
        for ni, nj in neighbors(i, j):
            if state[ni, nj] == 2 or state[ni, nj] == -1:
                continue  # Already accepted or obstacle
            # Upwind update: solve (max(Dx-, Dx+))^2 + (max(Dy-, Dy+))^2 = 1
            vals = []
            # x-direction
            ux_list = []
            if ni > 0 and state[ni-1, nj] == 2:
                ux_list.append(u[ni-1, nj])
            if ni < Nx-1 and state[ni+1, nj] == 2:
                ux_list.append(u[ni+1, nj])
            if ux_list:
                ux = min(ux_list)
            else:
                ux = np.inf
            # y-direction
            uy_list = []
            if nj > 0 and state[ni, nj-1] == 2:
                uy_list.append(u[ni, nj-1])
            if nj < Ny-1 and state[ni, nj+1] == 2:
                uy_list.append(u[ni, nj+1])
            if uy_list:
                uy = min(uy_list)
            else:
                uy = np.inf

            # Solve quadratic for upwind Eikonal update
            a = 0.0
            b = 0.0
            if ux < np.inf:
                a += 1.0/dx**2
                b += ux/dx**2
            if uy < np.inf:
                a += 1.0/dy**2
                b += uy/dy**2
            if a == 0:
                continue  # No accepted neighbors, skip for now

            discrim = b**2 - a*(ux**2/dx**2 + uy**2/dy**2 - 1.0)
            # Standard upwind update for Eikonal: see Sethian 1996
            if ux < np.inf and uy < np.inf:
                # Both directions available: solve quadratic
                tmp = (ux + uy)
                delta = tmp - np.sqrt(max(0.0, tmp**2 - (ux**2 + uy**2 - (dx**2 if dx==dy else 1.0))))
                # But we use the standard quadratic formula:
                # (u - ux)^2/dx^2 + (u - uy)^2/dy^2 = 1
                # For dx=dy:
                # (u - ux)^2 + (u - uy)^2 = dx^2
                # 2u^2 - 2u(ux+uy) + (ux^2 + uy^2 - dx^2) = 0
                # u = (ux+uy + sqrt(2*dx^2 - (ux-uy)^2))/2
                # General dx,dy:
                a = 1.0/dx**2 + 1.0/dy**2
                b = - (ux/dx**2 + uy/dy**2)
                c = (ux**2)/dx**2 + (uy**2)/dy**2 - 1.0
                disc = b**2 - a*c
                if disc < 0:
                    # fallback: take min+dx or min+dy
                    u_new = min(ux + dx, uy + dy)
                else:
                    u_new = (-b + np.sqrt(disc))/a
            elif ux < np.inf:
                u_new = ux + dx
            elif uy < np.inf:
                u_new = uy + dy
            else:
                continue  # No accepted neighbors

            if u_new < u[ni, nj]:
                u[ni, nj] = u_new
                heapq.heappush(heap, (u_new, ni, nj))
                state[ni, nj] = 1  # Narrow Band

    # Set obstacle points to np.nan for output clarity
    u[obstacle_mask] = np.nan

    # --- Residual computation ---
    # For each non-obstacle, non-seed point, compute |grad(u)| - 1
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if obstacle_mask[i, j]:
                residual[i, j] = np.nan
                continue
            if (i == seed_ix and j == seed_iy):
                residual[i, j] = 0.0
                continue
            # Upwind differences
            ux_minus = (u[i, j] - u[i-1, j])/dx if i > 0 and not obstacle_mask[i-1, j] else np.inf
            ux_plus  = (u[i+1, j] - u[i, j])/dx if i < Nx-1 and not obstacle_mask[i+1, j] else np.inf
            uy_minus = (u[i, j] - u[i, j-1])/dy if j > 0 and not obstacle_mask[i, j-1] else np.inf
            uy_plus  = (u[i, j+1] - u[i, j])/dy if j < Ny-1 and not obstacle_mask[i, j+1] else np.inf
            # Take one-sided upwind differences (min for each direction)
            dxu = min(ux_minus, ux_plus)
            dyu = min(uy_minus, uy_plus)
            # If both are inf, skip
            if np.isinf(dxu) and np.isinf(dyu):
                residual[i, j] = 0.0
                continue
            # Use only available directions
            grad_sq = 0.0
            if not np.isinf(dxu):
                grad_sq += dxu**2
            if not np.isinf(dyu):
                grad_sq += dyu**2
            grad = np.sqrt(grad_sq)
            residual[i, j] = grad - 1.0

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Output dictionary ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
