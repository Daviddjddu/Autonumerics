import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse domain and grid ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Helper: Obstacle mask ---
    excl = pde_spec.get("domain", {}).get("excluded_region", {})
    if excl.get("type", "") == "disk":
        cx, cy = excl.get("center", [0.5, 0.5])
        r = excl.get("radius", 0.15)
        obstacle_mask = ((X - cx) ** 2 + (Y - cy) ** 2) < r ** 2
    else:
        obstacle_mask = np.zeros_like(X, dtype=bool)

    # --- Helper: Seed point mask ---
    seed = pde_spec.get("boundary_conditions", {}).get("values", {}).get("Dirichlet_seed", {})
    seed_x, seed_y = seed.get("location", [0.1, 0.1])
    # Represent as a small ball of radius 1.5*dx to ensure at least one node
    seed_radius = 1.5 * max(dx, dy)
    seed_mask = ((X - seed_x) ** 2 + (Y - seed_y) ** 2) <= seed_radius ** 2

    # --- Helper: Outer boundary mask ---
    tol = 1e-12
    outer_mask = (np.abs(X - x_min) < tol) | (np.abs(X - x_max) < tol) | \
                 (np.abs(Y - y_min) < tol) | (np.abs(Y - y_max) < tol)

    # --- State-constraint mask: obstacle or outer boundary ---
    state_constraint_mask = obstacle_mask | outer_mask

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[seed_mask] = 0.0  # Dirichlet at seed

    # --- Fast Marching fallback for Eikonal equation ---
    # Since FEM on unstructured mesh is not feasible in pure NumPy, use upwind finite difference fast marching.
    # This is robust and respects state-constraint boundaries and obstacles.

    # Helper: upwind update at (i,j)
    def upwind_update(u, i, j):
        vals = []
        # x-direction
        if i > 0 and not state_constraint_mask[i-1, j]:
            vals.append(u[i-1, j])
        if i < Nx-1 and not state_constraint_mask[i+1, j]:
            vals.append(u[i+1, j])
        if len(vals) == 0:
            ux = np.inf
        else:
            ux = min(vals)
        vals = []
        # y-direction
        if j > 0 and not state_constraint_mask[i, j-1]:
            vals.append(u[i, j-1])
        if j < Ny-1 and not state_constraint_mask[i, j+1]:
            vals.append(u[i, j+1])
        if len(vals) == 0:
            uy = np.inf
        else:
            uy = min(vals)
        # Solve quadratic: ((u - ux)/dx)^2 + ((u - uy)/dy)^2 = 1
        a = 1.0 / dx ** 2
        b = 1.0 / dy ** 2
        terms = sorted([ux, uy])
        u1, u2 = terms
        # Standard Godunov upwind
        if np.abs(ux - uy) > dx + dy:
            # Use only the smaller neighbor
            u_new = min(ux + dx, uy + dy)
        else:
            # Both directions contribute
            disc = 2 * (a + b) * (a * ux ** 2 + b * uy ** 2) - (a + b) ** 2 * (ux + uy) ** 2 + (a + b) ** 2 * dx ** 2 * dy ** 2
            # But it's easier to use the explicit formula:
            tmp = a * ux + b * uy
            discrim = tmp ** 2 - (a + b) * (a * ux ** 2 + b * uy ** 2 - 1)
            if discrim < 0:
                u_new = min(ux + dx, uy + dy)
            else:
                u_new = (tmp + np.sqrt(discrim)) / (a + b)
        return u_new

    # --- Fast Marching Method (FSM) main loop ---
    # 0: Known (frozen), 1: Trial (narrow band), 2: Far
    status = np.full((Nx, Ny), 2, dtype=np.int8)
    status[seed_mask] = 0  # Known
    status[obstacle_mask] = -1  # Obstacle: never update
    status[outer_mask] = 0  # Treat outer boundary as state-constraint (frozen)
    # Initialize trial set: neighbors of seed
    trial_mask = np.zeros_like(u, dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            if status[i, j] == 0:
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        if status[ni, nj] == 2 and not obstacle_mask[ni, nj] and not outer_mask[ni, nj]:
                            status[ni, nj] = 1
                            trial_mask[ni, nj] = True
                            u[ni, nj] = upwind_update(u, ni, nj)
    # FSM loop
    import heapq
    heap = []
    for i in range(Nx):
        for j in range(Ny):
            if trial_mask[i, j]:
                heapq.heappush(heap, (u[i, j], i, j))
    while heap:
        val, i, j = heapq.heappop(heap)
        if status[i, j] == 0:
            continue  # Already frozen
        status[i, j] = 0  # Freeze
        # Update neighbors
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if status[ni, nj] == 2 and not obstacle_mask[ni, nj] and not outer_mask[ni, nj]:
                    u_new = upwind_update(u, ni, nj)
                    u[ni, nj] = u_new
                    status[ni, nj] = 1
                    heapq.heappush(heap, (u_new, ni, nj))
                elif status[ni, nj] == 1 and not obstacle_mask[ni, nj] and not outer_mask[ni, nj]:
                    u_new = upwind_update(u, ni, nj)
                    if u_new < u[ni, nj]:
                        u[ni, nj] = u_new
                        heapq.heappush(heap, (u_new, ni, nj))
    # Set obstacle and outer boundary to np.nan for clarity
    u[obstacle_mask] = np.nan
    u[outer_mask] = np.nan

    # --- Residual computation: |grad(u)| - 1 ---
    residual = np.zeros_like(u)
    # Use upwind finite differences
    for i in range(Nx):
        for j in range(Ny):
            if obstacle_mask[i, j] or outer_mask[i, j] or seed_mask[i, j]:
                residual[i, j] = 0.0
                continue
            # Upwind in x
            ux_p = (u[i, j] - u[i-1, j]) / dx if i > 0 and u[i-1, j] == u[i-1, j] else 0.0
            ux_m = (u[i+1, j] - u[i, j]) / dx if i < Nx-1 and u[i+1, j] == u[i+1, j] else 0.0
            if ux_p > 0:
                ux = ux_p
            elif ux_m < 0:
                ux = -ux_m
            else:
                ux = 0.0
            # Upwind in y
            uy_p = (u[i, j] - u[i, j-1]) / dy if j > 0 and u[i, j-1] == u[i, j-1] else 0.0
            uy_m = (u[i, j+1] - u[i, j]) / dy if j < Ny-1 and u[i, j+1] == u[i, j+1] else 0.0
            if uy_p > 0:
                uy = uy_p
            elif uy_m < 0:
                uy = -uy_m
            else:
                uy = 0.0
            grad_mag = np.sqrt(ux**2 + uy**2)
            residual[i, j] = grad_mag - 1.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    t_array = np.array([0.0])
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
