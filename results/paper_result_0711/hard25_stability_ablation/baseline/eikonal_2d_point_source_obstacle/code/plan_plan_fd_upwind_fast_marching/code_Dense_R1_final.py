import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    # Defaults
    Nx = plan.get('spatial_discretization', {}).get('Nx', 101)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 101)
    x_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    y_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle mask (disk exclusion) ---
    obs = pde_spec.get('domain', {}).get('exclusions', [])
    obstacle_mask = np.zeros((Nx, Ny), dtype=bool)
    for ex in obs:
        if ex.get('type', '') == 'disk':
            cx, cy = ex.get('center', [0.5, 0.5])
            r = ex.get('radius', 0.15)
            obstacle_mask = obstacle_mask | (((X - cx)**2 + (Y - cy)**2) < r**2)

    # --- Dirichlet seed (point source) ---
    seed_info = pde_spec.get('boundary_conditions', {}).get('values', {}).get('Dirichlet_seed', {})
    seed_loc = seed_info.get('location', [0.1, 0.1])
    seed_val = seed_info.get('value', 0.0)
    # Find nearest grid node to seed
    seed_ix = np.argmin(np.abs(x - seed_loc[0]))
    seed_iy = np.argmin(np.abs(y - seed_loc[1]))
    # Optionally, use a small ball around the seed for robustness
    seed_radius = max(dx, dy) * 1.5
    seed_mask = ((X - seed_loc[0])**2 + (Y - seed_loc[1])**2) <= seed_radius**2

    # --- State-constraint boundaries ---
    # Outer boundary: characteristics may not exit the square
    # Implemented by not updating outside domain and not allowing propagation through obstacle

    # --- Initialize solution arrays ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    known = np.zeros((Nx, Ny), dtype=bool)
    # Set obstacle points to np.inf and mark as known (never update)
    u[obstacle_mask] = np.inf
    known[obstacle_mask] = True
    # Set seed points to seed_val and mark as known
    u[seed_mask] = seed_val
    known[seed_mask] = True

    # --- Fast Marching Method (FMM) implementation ---
    # Use a simple upwind finite difference update for Eikonal |grad u| = 1
    # Only propagate into points not in obstacle and not yet known

    # Helper: get neighbors (4-connectivity)
    def neighbors(i, j):
        for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                yield ni, nj

    # Initialize trial set: points adjacent to known (seed) and not obstacle
    trial = []
    trial_mask = np.zeros((Nx, Ny), dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            if known[i,j]:
                for ni, nj in neighbors(i,j):
                    if not known[ni,nj] and not obstacle_mask[ni,nj] and not trial_mask[ni,nj]:
                        trial.append((ni, nj))
                        trial_mask[ni,nj] = True

    # Helper: upwind update at (i,j)
    def upwind_update(i, j):
        vals = []
        # x-direction
        ux = []
        if i > 0 and not obstacle_mask[i-1,j]:
            ux.append(u[i-1,j])
        if i < Nx-1 and not obstacle_mask[i+1,j]:
            ux.append(u[i+1,j])
        if ux:
            ax = min(ux)
        else:
            ax = np.inf
        # y-direction
        uy = []
        if j > 0 and not obstacle_mask[i,j-1]:
            uy.append(u[i,j-1])
        if j < Ny-1 and not obstacle_mask[i,j+1]:
            uy.append(u[i,j+1])
        if uy:
            ay = min(uy)
        else:
            ay = np.inf
        # Solve quadratic: ((u - ax)/dx)^2 + ((u - ay)/dy)^2 = 1
        # See Sethian's FMM book for details
        a, b = ax, ay
        dx2, dy2 = dx*dx, dy*dy
        # Sort so a <= b
        if a > b:
            a, b = b, a
            dx2, dy2 = dy2, dx2
        if np.isinf(a):
            if np.isinf(b):
                return np.inf
            else:
                return b + dy
        else:
            # Try to use both neighbors
            tmp = (a - b)
            disc = 2*(dx2 + dy2) - (tmp)**2
            if disc < 0:
                # Only one neighbor is usable
                return a + dx
            else:
                # Both neighbors
                numer = dx2*dy2 - (a - b)**2*dx2*dy2/(dx2 + dy2)
                s = (a*dy2 + b*dx2 + np.sqrt((a*dy2 + b*dx2)**2 - (dx2 + dy2)*((a**2)*dy2 + (b**2)*dx2 - dx2*dy2))) / (dx2 + dy2)
                # Standard FMM update
                # Solve: ((u - a)/dx)^2 + ((u - b)/dy)^2 = 1
                # Quadratic: Au^2 + Bu + C = 0
                A = 1/dx2 + 1/dy2
                B = -2*(a/dx2 + b/dy2)
                C = (a/dx)**2 + (b/dy)**2 - 1
                disc = B*B - 4*A*C
                if disc < 0:
                    return min(a + dx, b + dy)
                else:
                    u_new = (-B + np.sqrt(disc)) / (2*A)
                    return max(u_new, a, b)
    # Main FMM loop
    import heapq
    heap = []
    for (i,j) in trial:
        u_new = upwind_update(i,j)
        u[i,j] = u_new
        heapq.heappush(heap, (u_new, i, j))
    trial_mask[:,:] = False  # Will use heap for trial set

    while heap:
        u_val, i, j = heapq.heappop(heap)
        if known[i,j]:
            continue
        known[i,j] = True
        for ni, nj in neighbors(i,j):
            if known[ni,nj] or obstacle_mask[ni,nj]:
                continue
            u_new = upwind_update(ni, nj)
            if u_new < u[ni,nj]:
                u[ni,nj] = u_new
                heapq.heappush(heap, (u_new, ni, nj))

    # Set obstacle points to np.nan for clarity (optional)
    u[obstacle_mask] = np.nan

    # --- Residual computation ---
    # Compute |grad u| - 1 at each point (finite difference, upwind)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if obstacle_mask[i,j] or seed_mask[i,j]:
                residual[i,j] = 0.0
                continue
            # Upwind differences
            if i == 0:
                dux = (u[i+1,j] - u[i,j]) / dx
            elif i == Nx-1:
                dux = (u[i,j] - u[i-1,j]) / dx
            else:
                dux = max((u[i,j] - u[i-1,j])/dx, (u[i+1,j] - u[i,j])/dx, 0)
            if j == 0:
                duy = (u[i,j+1] - u[i,j]) / dy
            elif j == Ny-1:
                duy = (u[i,j] - u[i,j-1]) / dy
            else:
                duy = max((u[i,j] - u[i,j-1])/dy, (u[i,j+1] - u[i,j])/dy, 0)
            grad_mag = np.sqrt(dux**2 + duy**2)
            residual[i,j] = grad_mag - 1.0

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {'x': x, 'y': y}
    t_array = np.array([0.0])  # Steady-state problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
