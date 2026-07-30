import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle mask (disk exclusion) ---
    obstacle = domain.get("excluded_region", {})
    obs_type = obstacle.get("type", "")
    obs_center = obstacle.get("center", [0.5, 0.5])
    obs_radius = obstacle.get("radius", 0.15)
    if obs_type == "disk":
        obs_mask = ((X - obs_center[0])**2 + (Y - obs_center[1])**2) < obs_radius**2
    else:
        obs_mask = np.zeros_like(X, dtype=bool)

    # --- Seed (Dirichlet at point source) ---
    bc = pde_spec.get("boundary_conditions", {}).get("values", {})
    seed = bc.get("Dirichlet_seed", {})
    seed_loc = seed.get("location", [0.1, 0.1])
    seed_val = seed.get("value", 0.0)
    # Find nearest grid point to seed
    seed_ix = np.argmin(np.abs(x - seed_loc[0]))
    seed_iy = np.argmin(np.abs(y - seed_loc[1]))
    # Optionally, use a small ball around the seed
    seed_radius = 1.5 * max(dx, dy)
    seed_mask = ((X - seed_loc[0])**2 + (Y - seed_loc[1])**2) <= seed_radius**2

    # --- State-constraint boundaries: treat as impenetrable ---
    # Outer boundary mask
    tol = 1e-12
    outer_mask = (
        (np.abs(X - x_min) < tol) | (np.abs(X - x_max) < tol) |
        (np.abs(Y - y_min) < tol) | (np.abs(Y - y_max) < tol)
    )

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[seed_mask] = seed_val
    # Obstacle points: keep as np.inf (unreachable)
    u[obs_mask] = np.inf

    # --- Fast Marching Method (FMM) fallback for Eikonal ---
    # Since FEM on unstructured mesh is not feasible in pure NumPy, use FMM on structured grid.
    # This is robust and widely used for Eikonal equations.
    # State-constraint: do not update obstacle or outer boundary points.

    # Status flags: 0 = far, 1 = narrow band, 2 = accepted
    status = np.zeros((Nx, Ny), dtype=np.int8)
    status[obs_mask] = -1  # obstacle
    status[seed_mask] = 2  # accepted
    status[outer_mask] = -2  # outer boundary (state-constraint, not updated)

    # Initialize narrow band: neighbors of seed
    from heapq import heappush, heappop
    heap = []
    for i in range(Nx):
        for j in range(Ny):
            if status[i, j] == 2:
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        if status[ni, nj] == 0 and not obs_mask[ni, nj] and not outer_mask[ni, nj]:
                            # Compute tentative value
                            val = _eikonal_update(u, ni, nj, dx, dy, status)
                            u[ni, nj] = val
                            status[ni, nj] = 1
                            heappush(heap, (val, ni, nj))

    # Main FMM loop
    while heap:
        val, i, j = heappop(heap)
        if status[i, j] == 2:
            continue
        status[i, j] = 2  # accepted
        # Update neighbors
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if status[ni, nj] == 0 and not obs_mask[ni, nj] and not outer_mask[ni, nj]:
                    new_val = _eikonal_update(u, ni, nj, dx, dy, status)
                    u[ni, nj] = new_val
                    status[ni, nj] = 1
                    heappush(heap, (new_val, ni, nj))
                elif status[ni, nj] == 1 and not obs_mask[ni, nj] and not outer_mask[ni, nj]:
                    new_val = _eikonal_update(u, ni, nj, dx, dy, status)
                    if new_val < u[ni, nj]:
                        u[ni, nj] = new_val
                        heappush(heap, (new_val, ni, nj))

    # Set unreachable points (outside domain or inside obstacle) to np.inf
    u[obs_mask] = np.inf
    u[outer_mask] = np.inf

    # --- Residual computation ---
    # For Eikonal: residual = |grad(u)| - 1
    residual = np.zeros_like(u)
    # Use upwind differences
    for i in range(Nx):
        for j in range(Ny):
            if obs_mask[i, j] or outer_mask[i, j]:
                residual[i, j] = 0.0
                continue
            ux = _upwind_grad(u, i, j, axis=0, dx=dx, obs_mask=obs_mask|outer_mask)
            uy = _upwind_grad(u, i, j, axis=1, dx=dy, obs_mask=obs_mask|outer_mask)
            grad_mag = np.sqrt(ux**2 + uy**2)
            residual[i, j] = grad_mag - 1.0

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }

def _eikonal_update(u, i, j, dx, dy, status):
    # Helper for FMM: upwind update at (i,j)
    Nx, Ny = u.shape
    vals = []
    # x-direction
    ux = []
    if i > 0 and status[i-1, j] == 2:
        ux.append(u[i-1, j])
    if i < Nx-1 and status[i+1, j] == 2:
        ux.append(u[i+1, j])
    if ux:
        ux_min = min(ux)
    else:
        ux_min = np.inf
    # y-direction
    uy = []
    if j > 0 and status[i, j-1] == 2:
        uy.append(u[i, j-1])
    if j < Ny-1 and status[i, j+1] == 2:
        uy.append(u[i, j+1])
    if uy:
        uy_min = min(uy)
    else:
        uy_min = np.inf

    # Solve quadratic for update
    a = 0.0
    b = 0.0
    c = -1.0
    if ux_min < np.inf:
        a += 1.0 / dx**2
        b -= 2.0 * ux_min / dx**2
        c += ux_min**2 / dx**2
    if uy_min < np.inf:
        a += 1.0 / dy**2
        b -= 2.0 * uy_min / dy**2
        c += uy_min**2 / dy**2
    if a == 0.0:
        return np.inf
    disc = b**2 - 4*a*c
    if disc < 0:
        # Only one neighbor available
        return min(ux_min, uy_min) + min(dx, dy)
    sol = (-b + np.sqrt(disc)) / (2*a)
    return sol

def _upwind_grad(u, i, j, axis, dx, obs_mask):
    # Upwind finite difference for Eikonal residual
    Nx, Ny = u.shape
    if axis == 0:
        # x-direction
        vals = []
        if i > 0 and not obs_mask[i-1, j]:
            vals.append(u[i, j] - u[i-1, j])
        if i < Nx-1 and not obs_mask[i+1, j]:
            vals.append(u[i+1, j] - u[i, j])
        if vals:
            return max(0.0, max(vals)) / dx
        else:
            return 0.0
    elif axis == 1:
        # y-direction
        vals = []
        if j > 0 and not obs_mask[i, j-1]:
            vals.append(u[i, j] - u[i, j-1])
        if j < Ny-1 and not obs_mask[i, j+1]:
            vals.append(u[i, j+1] - u[i, j])
        if vals:
            return max(0.0, max(vals)) / dx
        else:
            return 0.0
    else:
        return 0.0
