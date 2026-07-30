import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_grid(Nx, Ny, x_bounds, y_bounds):
        x = np.linspace(x_bounds[0], x_bounds[1], Nx)
        y = np.linspace(y_bounds[0], y_bounds[1], Ny)
        return x, y

    def disk_mask(x, y, center, radius):
        X, Y = np.meshgrid(x, y, indexing='ij')
        return ((X - center[0])**2 + (Y - center[1])**2) < radius**2

    def seed_mask(x, y, seed_loc, seed_radius):
        X, Y = np.meshgrid(x, y, indexing='ij')
        return ((X - seed_loc[0])**2 + (Y - seed_loc[1])**2) < seed_radius**2

    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 1.0])
    y_bounds = domain.get("bounds", {}).get("y", [0.0, 1.0])
    obstacle = None
    for excl in domain.get("exclusions", []):
        if excl.get("type", "") == "disk":
            obstacle = excl
    obstacle_center = obstacle.get("center", [0.5, 0.5]) if obstacle else [0.5, 0.5]
    obstacle_radius = obstacle.get("radius", 0.15) if obstacle else 0.15

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx")
    Ny = plan.get("spatial_discretization", {}).get("Ny")
    if Nx is None or Ny is None:
        Nx = Ny = 101  # Default for 2D
    Nx = min(Nx, 201)
    Ny = min(Ny, 201)

    x, y = get_grid(Nx, Ny, x_bounds, y_bounds)
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for valid domain (outside obstacle) ---
    mask_obstacle = disk_mask(x, y, obstacle_center, obstacle_radius)
    mask_valid = ~mask_obstacle

    # --- Seed/Dirichlet data ---
    seed_info = pde_spec.get("boundary_conditions", {}).get("values", {}).get("Dirichlet_seed", {})
    seed_loc = seed_info.get("location", [0.1, 0.1])
    seed_value = seed_info.get("value", 0.0)
    seed_radius = 1.5 * max(dx, dy)
    mask_seed = seed_mask(x, y, seed_loc, seed_radius)
    if not np.any(mask_seed):
        dist = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
        i0, j0 = np.unravel_index(np.argmin(dist), dist.shape)
        mask_seed = np.zeros_like(X, dtype=bool)
        mask_seed[i0, j0] = True

    # --- State-constraint boundaries: outer square and obstacle ---
    mask_outer = np.zeros_like(X, dtype=bool)
    mask_outer[0, :] = True
    mask_outer[-1, :] = True
    mask_outer[:, 0] = True
    mask_outer[:, -1] = True

    # --- Initialization ---
    u = np.full((Nx, Ny), np.inf)
    u[mask_seed] = seed_value
    u[mask_obstacle] = np.inf

    # --- Fast Marching Method (robust fallback for Eikonal) ---
    # Use a simple upwind update, propagate from seed, never update obstacle or outside
    # Use a heap-based approach for efficiency and stability

    import heapq

    # Status flags: 0 = far, 1 = narrow band, 2 = accepted
    status = np.zeros((Nx, Ny), dtype=np.int8)
    status[mask_obstacle] = -1  # obstacle
    status[mask_seed] = 2       # accepted

    heap = []
    # Initialize narrow band: neighbors of seed
    for i in range(Nx):
        for j in range(Ny):
            if mask_seed[i, j]:
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        if mask_valid[ni, nj] and status[ni, nj] == 0:
                            # Compute tentative value
                            vals = []
                            # x-direction
                            if ni > 0 and status[ni-1, nj] == 2:
                                vals.append((u[ni-1, nj], dx))
                            if ni < Nx-1 and status[ni+1, nj] == 2:
                                vals.append((u[ni+1, nj], dx))
                            # y-direction
                            if nj > 0 and status[ni, nj-1] == 2:
                                vals.append((u[ni, nj-1], dy))
                            if nj < Ny-1 and status[ni, nj+1] == 2:
                                vals.append((u[ni, nj+1], dy))
                            if len(vals) == 0:
                                continue
                            elif len(vals) == 1:
                                u_new = vals[0][0] + vals[0][1]
                            else:
                                a1, d1 = vals[0]
                                a2, d2 = vals[1] if len(vals) > 1 else (np.inf, 1)
                                aa = 1.0/d1**2 + 1.0/d2**2
                                bb = -2*(a1/d1**2 + a2/d2**2)
                                cc = (a1**2)/d1**2 + (a2**2)/d2**2 - 1.0
                                disc = bb**2 - 4*aa*cc
                                if disc < 0:
                                    u_new = min(a1 + d1, a2 + d2)
                                else:
                                    sqrt_disc = np.sqrt(disc)
                                    u_candidate = (-bb + sqrt_disc) / (2*aa)
                                    if u_candidate >= max(a1, a2):
                                        u_new = u_candidate
                                    else:
                                        u_new = min(a1 + d1, a2 + d2)
                            u[ni, nj] = min(u[ni, nj], u_new)
                            heapq.heappush(heap, (u[ni, nj], ni, nj))
                            status[ni, nj] = 1  # narrow band

    # Main loop
    while heap:
        val, i, j = heapq.heappop(heap)
        if status[i, j] == 2:
            continue
        status[i, j] = 2  # accepted
        # Update neighbors
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if not mask_valid[ni, nj]:
                    continue
                if status[ni, nj] == 2 or status[ni, nj] == -1:
                    continue
                vals = []
                # x-direction
                if ni > 0 and status[ni-1, nj] == 2:
                    vals.append((u[ni-1, nj], dx))
                if ni < Nx-1 and status[ni+1, nj] == 2:
                    vals.append((u[ni+1, nj], dx))
                # y-direction
                if nj > 0 and status[ni, nj-1] == 2:
                    vals.append((u[ni, nj-1], dy))
                if nj < Ny-1 and status[ni, nj+1] == 2:
                    vals.append((u[ni, nj+1], dy))
                if len(vals) == 0:
                    continue
                elif len(vals) == 1:
                    u_new = vals[0][0] + vals[0][1]
                else:
                    a1, d1 = vals[0]
                    a2, d2 = vals[1] if len(vals) > 1 else (np.inf, 1)
                    aa = 1.0/d1**2 + 1.0/d2**2
                    bb = -2*(a1/d1**2 + a2/d2**2)
                    cc = (a1**2)/d1**2 + (a2**2)/d2**2 - 1.0
                    disc = bb**2 - 4*aa*cc
                    if disc < 0:
                        u_new = min(a1 + d1, a2 + d2)
                    else:
                        sqrt_disc = np.sqrt(disc)
                        u_candidate = (-bb + sqrt_disc) / (2*aa)
                        if u_candidate >= max(a1, a2):
                            u_new = u_candidate
                        else:
                            u_new = min(a1 + d1, a2 + d2)
                if u_new < u[ni, nj]:
                    u[ni, nj] = u_new
                    heapq.heappush(heap, (u[ni, nj], ni, nj))
                    status[ni, nj] = 1  # narrow band

    # Enforce boundary and obstacle values
    u[mask_seed] = seed_value
    u[mask_obstacle] = np.inf

    # --- Compute residual ---
    grad_u = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask_valid[i, j] or mask_seed[i, j] or mask_obstacle[i, j]:
                grad_u[i, j] = 0.0
                continue
            # Upwind in x
            ux_minus = u[i, j] - u[i-1, j] if i > 0 and mask_valid[i-1, j] else np.inf
            ux_plus  = u[i+1, j] - u[i, j] if i < Nx-1 and mask_valid[i+1, j] else np.inf
            dxm = ux_minus/dx if ux_minus != np.inf else np.inf
            dxp = ux_plus/dx if ux_plus != np.inf else np.inf
            dx_up = 0.0
            if dxm != np.inf and dxm < 0:
                dx_up = abs(dxm)
            elif dxp != np.inf and dxp > 0:
                dx_up = abs(dxp)
            # Upwind in y
            uy_minus = u[i, j] - u[i, j-1] if j > 0 and mask_valid[i, j-1] else np.inf
            uy_plus  = u[i, j+1] - u[i, j] if j < Ny-1 and mask_valid[i, j+1] else np.inf
            dym = uy_minus/dy if uy_minus != np.inf else np.inf
            dyp = uy_plus/dy if uy_plus != np.inf else np.inf
            dy_up = 0.0
            if dym != np.inf and dym < 0:
                dy_up = abs(dym)
            elif dyp != np.inf and dyp > 0:
                dy_up = abs(dyp)
            grad_u[i, j] = np.sqrt(dx_up**2 + dy_up**2)
    residual = np.zeros_like(u)
    residual[mask_valid] = grad_u[mask_valid] - 1.0
    residual[~mask_valid] = 0.0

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