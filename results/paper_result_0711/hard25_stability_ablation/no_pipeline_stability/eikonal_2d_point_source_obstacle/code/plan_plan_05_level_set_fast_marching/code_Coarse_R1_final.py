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

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle: disk exclusion ---
    # Disk: center (0.5,0.5), radius 0.15
    exclusions = pde_spec.get("domain", {}).get("exclusions", [])
    obstacle_center = (0.5, 0.5)
    obstacle_radius = 0.15
    for exc in exclusions:
        if exc.get("type", "") == "disk":
            obstacle_center = tuple(exc.get("center", [0.5, 0.5]))
            obstacle_radius = exc.get("radius", 0.15)
    xc, yc = obstacle_center
    rc = obstacle_radius

    # Level set function: signed distance to obstacle boundary (negative inside)
    phi_obstacle = np.sqrt((X - xc) ** 2 + (Y - yc) ** 2) - rc
    obstacle_mask = phi_obstacle < 0  # True inside obstacle

    # --- Dirichlet seed at (0.1,0.1) ---
    seed_loc = (0.1, 0.1)
    bc_vals = pde_spec.get("boundary_conditions", {}).get("values", {})
    if "Dirichlet_seed" in bc_vals:
        seed_loc = tuple(bc_vals["Dirichlet_seed"].get("location", [0.1, 0.1]))
    seed_x, seed_y = seed_loc
    # Find closest grid node to seed
    seed_i = np.argmin(np.abs(x - seed_x))
    seed_j = np.argmin(np.abs(y - seed_y))

    # --- State-constraint boundaries ---
    # Outer boundary: characteristics may not exit the square
    # We enforce this by not updating outside the domain (handled by grid)
    # Obstacle: do not update inside obstacle

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    # Set seed value
    u[seed_i, seed_j] = 0.0

    # --- Mask for valid domain (True: updatable) ---
    valid_mask = ~obstacle_mask
    # For robustness, also mask out the seed point from being updated
    valid_mask[seed_i, seed_j] = True  # Seed is valid

    # --- Fast Marching Method (FMM) ---
    # We use a simple heapless FMM for robustness and simplicity.
    # Status: 0 = far, 1 = narrow band, 2 = accepted
    status = np.zeros((Nx, Ny), dtype=np.int8)
    status[obstacle_mask] = -1  # -1: obstacle, never updated
    status[seed_i, seed_j] = 2  # accepted

    # Initialize narrow band: neighbors of seed
    from collections import deque
    narrow_band = []
    for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
        ni, nj = seed_i + di, seed_j + dj
        if 0 <= ni < Nx and 0 <= nj < Ny and valid_mask[ni, nj] and status[ni, nj] == 0:
            # Compute tentative value using upwind
            u_new = _eikonal_update(u, ni, nj, dx, dy, status)
            u[ni, nj] = u_new
            status[ni, nj] = 1
            narrow_band.append((u_new, ni, nj))
    # Convert to list for heap-like behavior
    import heapq
    heapq.heapify(narrow_band)

    # Main FMM loop
    while narrow_band:
        # Pop narrow band point with smallest u
        u_min, i_min, j_min = heapq.heappop(narrow_band)
        if status[i_min, j_min] == 2:
            continue  # Already accepted
        status[i_min, j_min] = 2  # Accept this point

        # Update neighbors
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i_min + di, j_min + dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if not valid_mask[ni, nj]:
                    continue
                if status[ni, nj] == 2:
                    continue  # Already accepted
                # Compute tentative value using upwind
                u_new = _eikonal_update(u, ni, nj, dx, dy, status)
                if u_new < u[ni, nj]:
                    u[ni, nj] = u_new
                    heapq.heappush(narrow_band, (u_new, ni, nj))
                    status[ni, nj] = 1  # Narrow band

    # Set obstacle region to np.nan for clarity (not part of domain)
    u[obstacle_mask] = np.nan

    # --- Residual computation ---
    # For each valid point, compute |grad(u)| - 1 using first-order upwind
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not valid_mask[i, j] or np.isnan(u[i, j]) or np.isinf(u[i, j]):
                residual[i, j] = 0.0
                continue
            # Upwind differences
            ux_minus = (u[i, j] - u[i-1, j]) / dx if i > 0 else 0.0
            ux_plus  = (u[i+1, j] - u[i, j]) / dx if i < Nx-1 else 0.0
            uy_minus = (u[i, j] - u[i, j-1]) / dy if j > 0 else 0.0
            uy_plus  = (u[i, j+1] - u[i, j]) / dy if j < Ny-1 else 0.0
            ux = max(ux_minus, 0)**2 + max(-ux_plus, 0)**2
            uy = max(uy_minus, 0)**2 + max(-uy_plus, 0)**2
            grad_u = np.sqrt(ux + uy)
            residual[i, j] = grad_u - 1.0

    # --- Output formatting ---
    t_array = np.array([0.0])  # Steady problem
    coords = {"x": x, "y": y}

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

def _eikonal_update(u, i, j, dx, dy, status):
    # Helper for FMM: upwind update at (i,j)
    Nx, Ny = u.shape
    # For each direction, use accepted neighbors only
    ux_list = []
    if i > 0 and status[i-1, j] == 2:
        ux_list.append(u[i-1, j])
    if i < Nx-1 and status[i+1, j] == 2:
        ux_list.append(u[i+1, j])
    uy_list = []
    if j > 0 and status[i, j-1] == 2:
        uy_list.append(u[i, j-1])
    if j < Ny-1 and status[i, j+1] == 2:
        uy_list.append(u[i, j+1])
    # If no accepted neighbors, return inf
    if not ux_list and not uy_list:
        return np.inf
    # Solve quadratic for upwind update
    a = []
    b = []
    if ux_list:
        a.append(1.0 / dx**2)
        b.append(min(ux_list))
    if uy_list:
        a.append(1.0 / dy**2)
        b.append(min(uy_list))
    if len(a) == 2:
        # Both directions
        a1, a2 = a
        b1, b2 = b
        tmp = (a1 * b1 + a2 * b2)
        disc = tmp**2 - (a1 + a2) * (a1 * b1**2 + a2 * b2**2 - 1.0)
        if disc < 0:
            # Use one-sided
            val = min(b1 + dx, b2 + dy)
        else:
            val = (tmp + np.sqrt(disc)) / (a1 + a2)
    else:
        # Only one direction
        val = b[0] + (dx if len(a) == 1 and ux_list else dy)
    return val
