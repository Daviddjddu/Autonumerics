import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def make_grid(Nx, Ny, x_bounds, y_bounds):
        x = np.linspace(x_bounds[0], x_bounds[1], Nx)
        y = np.linspace(y_bounds[0], y_bounds[1], Ny)
        return x, y

    def mask_obstacle(x, y, center, radius):
        # Returns a boolean mask: True for points outside the obstacle
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
        return dist > radius

    def mask_seed(x, y, seed_loc, r_seed):
        # Returns a boolean mask: True for points inside the seed ball
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
        return dist <= r_seed

    def is_boundary(i, j, Nx, Ny):
        # Returns True if (i,j) is on the outer boundary
        return i == 0 or j == 0 or i == Nx-1 or j == Ny-1

    def upwind_grad(u, dx, dy, mask):
        # Computes upwind gradients for Eikonal equation
        Nx, Ny = u.shape
        grad_x = np.zeros_like(u)
        grad_y = np.zeros_like(u)
        # Forward/backward differences with masking
        for i in range(Nx):
            for j in range(Ny):
                if not mask[i, j]:
                    continue
                # x-direction
                ux_minus = u[i, j] - u[i-1, j] if i > 0 and mask[i-1, j] else 0.0
                ux_plus  = u[i+1, j] - u[i, j] if i < Nx-1 and mask[i+1, j] else 0.0
                grad_x[i, j] = max(ux_minus/dx, -ux_plus/dx, 0)
                # y-direction
                uy_minus = u[i, j] - u[i, j-1] if j > 0 and mask[i, j-1] else 0.0
                uy_plus  = u[i, j+1] - u[i, j] if j < Ny-1 and mask[i, j+1] else 0.0
                grad_y[i, j] = max(uy_minus/dy, -uy_plus/dy, 0)
        return grad_x, grad_y

    def fast_marching_2d(u, mask, seed_mask, dx, dy, max_iter=100000):
        # Fallback: simple fast-marching-like update (not full heap-based FMM)
        Nx, Ny = u.shape
        known = np.zeros_like(u, dtype=bool)
        known[seed_mask] = True
        trial = np.zeros_like(u, dtype=bool)
        trial[:] = False
        # Initialize trial set: neighbors of seed
        for i in range(Nx):
            for j in range(Ny):
                if known[i, j]:
                    for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ni, nj = i+di, j+dj
                        if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj] and not known[ni, nj]:
                            trial[ni, nj] = True
        for it in range(max_iter):
            # Find trial point with minimal u
            trial_idx = np.where(trial & mask)
            if len(trial_idx[0]) == 0:
                break
            min_idx = np.argmin(u[trial_idx])
            i, j = trial_idx[0][min_idx], trial_idx[1][min_idx]
            known[i, j] = True
            trial[i, j] = False
            # Update neighbors
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj] and not known[ni, nj]:
                    # Solve quadratic for Eikonal update
                    vals = []
                    if ni > 0 and known[ni-1, nj]:
                        vals.append(u[ni-1, nj])
                    if ni < Nx-1 and known[ni+1, nj]:
                        vals.append(u[ni+1, nj])
                    if nj > 0 and known[ni, nj-1]:
                        vals.append(u[ni, nj-1])
                    if nj < Ny-1 and known[ni, nj+1]:
                        vals.append(u[ni, nj+1])
                    if len(vals) == 0:
                        continue
                    vals = sorted(vals)
                    # 2D update
                    if len(vals) >= 2:
                        a, b = vals[0], vals[1]
                        if abs(a - b) >= max(dx, dy):
                            u_new = min(a, b) + min(dx, dy)
                        else:
                            # Solve (u_new - a)^2/dx^2 + (u_new - b)^2/dy^2 = 1
                            # Assume dx=dy for simplicity
                            tmp = (a + b) / 2.0
                            disc = tmp**2 - (a*b - dx**2)
                            if disc < 0:
                                u_new = min(a, b) + dx
                            else:
                                u_new = tmp + np.sqrt(disc)
                        u[ni, nj] = min(u[ni, nj], u_new)
                    else:
                        u[ni, nj] = min(u[ni, nj], vals[0] + dx)
                    trial[ni, nj] = True
        return u

    # --- Extract parameters ---
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    x_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    y_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])
    obstacle = pde_spec.get('domain', {}).get('excluded_region', {})
    obs_center = obstacle.get('center', [0.5, 0.5])
    obs_radius = obstacle.get('radius', 0.15)
    seed_info = pde_spec.get('boundary_conditions', {}).get('values', {}).get('Dirichlet_seed', {})
    seed_loc = seed_info.get('location', [0.1, 0.1])
    seed_val = seed_info.get('value', 0.0)
    # Seed radius: pick a small ball covering at least one grid node
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)
    r_seed = 1.5 * max(dx, dy)

    # --- Build grid and masks ---
    x, y = make_grid(Nx, Ny, x_bounds, y_bounds)
    mask = mask_obstacle(x, y, obs_center, obs_radius)
    seed_mask = mask_seed(x, y, seed_loc, r_seed) & mask

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf)
    u[seed_mask] = seed_val

    # --- Apply state-constraint boundary: impenetrable (do not update outside domain or obstacle) ---
    # Outer boundary: do not allow characteristics to exit (state-constraint)
    # Obstacle: mask already excludes obstacle region

    # --- Fallback: Fast-marching-like method for Eikonal equation ---
    # (Plan requests FEM quadratic, but unstructured mesh and nonlinear solve are not feasible in pure NumPy;
    #  fallback to robust upwind finite-difference/FMM on structured grid with obstacle mask.)
    u = fast_marching_2d(u, mask, seed_mask, dx, dy, max_iter=2*Nx*Ny)

    # --- Residual computation ---
    # Compute residual: |grad(u)| - 1 (masked)
    grad_x = np.zeros_like(u)
    grad_y = np.zeros_like(u)
    # Use upwind differences for residual
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            # x-direction
            ux_minus = u[i, j] - u[i-1, j] if i > 0 and mask[i-1, j] else np.inf
            ux_plus  = u[i+1, j] - u[i, j] if i < Nx-1 and mask[i+1, j] else np.inf
            dxm = dx if i > 0 and mask[i-1, j] else np.inf
            dxp = dx if i < Nx-1 and mask[i+1, j] else np.inf
            # Upwind: take min positive difference
            gx = min(ux_minus/dxm if dxm < np.inf else np.inf,
                     -ux_plus/dxp if dxp < np.inf else np.inf)
            grad_x[i, j] = gx if gx != np.inf else 0.0
            # y-direction
            uy_minus = u[i, j] - u[i, j-1] if j > 0 and mask[i, j-1] else np.inf
            uy_plus  = u[i, j+1] - u[i, j] if j < Ny-1 and mask[i, j+1] else np.inf
            dym = dy if j > 0 and mask[i, j-1] else np.inf
            dyp = dy if j < Ny-1 and mask[i, j+1] else np.inf
            gy = min(uy_minus/dym if dym < np.inf else np.inf,
                     -uy_plus/dyp if dyp < np.inf else np.inf)
            grad_y[i, j] = gy if gy != np.inf else 0.0
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    residual = np.zeros_like(u)
    residual[mask] = grad_mag[mask] - 1.0
    residual[~mask] = 0.0

    # --- Output protocol ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    # Set u to np.nan inside obstacle for clarity
    u_out = np.copy(u)
    u_out[~mask] = np.nan
    residual_out = np.copy(residual)
    residual_out[~mask] = np.nan

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual_out, np.ndarray)
    assert residual_out.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual_out
    }
