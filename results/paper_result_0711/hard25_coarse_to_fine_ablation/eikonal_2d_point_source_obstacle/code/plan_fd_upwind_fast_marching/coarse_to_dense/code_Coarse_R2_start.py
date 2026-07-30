import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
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

    # 2D meshgrid for coordinates
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle mask ---
    # Disk at (0.5,0.5) radius 0.15 excluded
    obstacle = np.zeros((Nx, Ny), dtype=bool)
    obs_center = np.array([0.5, 0.5])
    obs_radius = 0.15
    dist_to_obs_center = np.sqrt((X - obs_center[0])**2 + (Y - obs_center[1])**2)
    obstacle[dist_to_obs_center <= obs_radius] = True

    # --- Seed point (Dirichlet) ---
    seed_loc = np.array([0.1, 0.1])
    # Find nearest grid node to seed
    seed_ix = np.argmin(np.abs(x - seed_loc[0]))
    seed_iy = np.argmin(np.abs(y - seed_loc[1]))
    seed_mask = np.zeros((Nx, Ny), dtype=bool)
    seed_mask[seed_ix, seed_iy] = True

    # --- State-constraint boundaries ---
    # Outer boundary: characteristics cannot exit, so treat as impenetrable
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True

    # Obstacle boundary: already handled by obstacle mask

    # --- Fast Marching Method (FMM) implementation ---
    # We use a simple upwind finite difference FMM for |grad(u)| = 1
    # States: 0 = far, 1 = narrow band, 2 = accepted
    FAR = 0
    BAND = 1
    ACCEPTED = 2

    state = np.full((Nx, Ny), FAR, dtype=np.uint8)
    u = np.full((Nx, Ny), np.inf, dtype=float)

    # Set seed point
    u[seed_mask] = 0.0
    state[seed_mask] = ACCEPTED

    # Mark obstacle and boundary as "accepted" with inf value (never updated)
    u[obstacle] = np.inf
    state[obstacle] = ACCEPTED
    u[boundary_mask] = np.inf
    state[boundary_mask] = ACCEPTED

    # Helper: get neighbors (4-connectivity)
    def neighbors(i, j):
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                yield ni, nj

    # Initialize narrow band: neighbors of seed point that are not obstacle/boundary
    from heapq import heappush, heappop
    heap = []
    for i in range(Nx):
        for j in range(Ny):
            if state[i,j] == ACCEPTED:
                for ni, nj in neighbors(i,j):
                    if state[ni, nj] == FAR and not obstacle[ni, nj] and not boundary_mask[ni, nj]:
                        # Compute tentative value using upwind FD
                        vals = []
                        # x-direction
                        if ni > 0 and state[ni-1, nj] == ACCEPTED:
                            vals.append(u[ni-1, nj])
                        if ni < Nx-1 and state[ni+1, nj] == ACCEPTED:
                            vals.append(u[ni+1, nj])
                        # y-direction
                        if nj > 0 and state[ni, nj-1] == ACCEPTED:
                            vals.append(u[ni, nj-1])
                        if nj < Ny-1 and state[ni, nj+1] == ACCEPTED:
                            vals.append(u[ni, nj+1])
                        if len(vals) == 0:
                            continue
                        u_new = min(vals) + min(dx, dy)
                        u[ni, nj] = u_new
                        state[ni, nj] = BAND
                        heappush(heap, (u_new, ni, nj))

    # Main FMM loop
    while heap:
        u_min, i, j = heappop(heap)
        if state[i, j] == ACCEPTED:
            continue
        state[i, j] = ACCEPTED
        # Update neighbors
        for ni, nj in neighbors(i, j):
            if state[ni, nj] != FAR or obstacle[ni, nj] or boundary_mask[ni, nj]:
                continue
            # Upwind update: solve quadratic for Eikonal
            ux = []
            uy = []
            # x-direction
            if ni > 0 and state[ni-1, nj] == ACCEPTED:
                ux.append(u[ni-1, nj])
            if ni < Nx-1 and state[ni+1, nj] == ACCEPTED:
                ux.append(u[ni+1, nj])
            # y-direction
            if nj > 0 and state[ni, nj-1] == ACCEPTED:
                uy.append(u[ni, nj-1])
            if nj < Ny-1 and state[ni, nj+1] == ACCEPTED:
                uy.append(u[ni, nj+1])
            # Use smallest neighbor in each direction
            if len(ux) == 0:
                tx = np.inf
            else:
                tx = min(ux)
            if len(uy) == 0:
                ty = np.inf
            else:
                ty = min(uy)
            # Solve quadratic equation for Eikonal update
            # (u - tx)^2/dx^2 + (u - ty)^2/dy^2 = 1
            # Let a = 1/dx^2 + 1/dy^2, b = -2(tx/dx^2 + ty/dy^2), c = tx^2/dx^2 + ty^2/dy^2 - 1
            a = 0.0
            b = 0.0
            c = -1.0
            if tx < np.inf:
                a += 1.0/dx**2
                b -= 2.0*tx/dx**2
                c += tx**2/dx**2
            if ty < np.inf:
                a += 1.0/dy**2
                b -= 2.0*ty/dy**2
                c += ty**2/dy**2
            if a == 0.0:
                continue  # No accepted neighbors
            disc = b**2 - 4*a*c
            if disc < 0:
                # fallback: use min(tx, ty) + min(dx, dy)
                u_new = min(tx, ty) + min(dx, dy)
            else:
                u_new = (-b + np.sqrt(disc)) / (2*a)
                # Ensure causality: u_new >= max(tx, ty)
                if u_new < max(tx, ty):
                    u_new = max(tx, ty) + min(dx, dy)
            if u_new < u[ni, nj]:
                u[ni, nj] = u_new
                heappush(heap, (u_new, ni, nj))
                state[ni, nj] = BAND

    # Set obstacle and boundary values to np.nan for clarity
    u[obstacle] = np.nan
    u[boundary_mask] = np.nan

    # --- Residual computation ---
    # Compute |grad(u)| - 1 at each point (finite difference, one-sided upwind)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if obstacle[i, j] or boundary_mask[i, j] or np.isnan(u[i, j]):
                residual[i, j] = 0.0
                continue
            # Upwind differences
            uxm = u[i, j] - u[i-1, j] if i > 0 and not np.isnan(u[i-1, j]) else np.inf
            uxp = u[i+1, j] - u[i, j] if i < Nx-1 and not np.isnan(u[i+1, j]) else np.inf
            uym = u[i, j] - u[i, j-1] if j > 0 and not np.isnan(u[i, j-1]) else np.inf
            uyp = u[i, j+1] - u[i, j] if j < Ny-1 and not np.isnan(u[i, j+1]) else np.inf
            dxm = dx
            dxp = dx
            dym = dy
            dyp = dy
            # Take minimum positive upwind difference in each direction
            dxu = min(uxm/dxm if uxm >= 0 else np.inf, uxp/dxp if uxp >= 0 else np.inf)
            dyu = min(uym/dym if uym >= 0 else np.inf, uyp/dyp if uyp >= 0 else np.inf)
            # If both are inf, set residual to 0
            if np.isinf(dxu) and np.isinf(dyu):
                residual[i, j] = 0.0
            else:
                # Use upwind: only include directions with finite difference
                grad_sq = 0.0
                if not np.isinf(dxu):
                    grad_sq += dxu**2
                if not np.isinf(dyu):
                    grad_sq += dyu**2
                residual[i, j] = np.sqrt(grad_sq) - 1.0

    # --- Output formatting ---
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
