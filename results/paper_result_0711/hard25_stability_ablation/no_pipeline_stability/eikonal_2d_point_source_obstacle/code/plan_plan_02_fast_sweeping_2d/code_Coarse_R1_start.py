import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid setup ---
    # Extract grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Obstacle mask: disk at (0.5,0.5), radius 0.15
    obs_center = np.array([0.5, 0.5])
    obs_radius = 0.15
    obstacle_mask = ((X - obs_center[0])**2 + (Y - obs_center[1])**2) < obs_radius**2
    # Dirichlet seed at (0.1,0.1): find nearest grid point
    seed_loc = np.array([0.1, 0.1])
    dist_to_seed = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
    seed_idx = np.unravel_index(np.argmin(dist_to_seed), dist_to_seed.shape)
    # Optionally, use a small ball around the seed for robustness
    seed_radius = 1.5 * max(dx, dy)
    seed_mask = dist_to_seed <= seed_radius
    # State-constraint: do not update outside domain or inside obstacle
    update_mask = (~obstacle_mask).copy()
    # --- Initialization ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[seed_mask] = 0.0
    # For fixed seed, mark as not updatable
    fixed_mask = np.zeros_like(u, dtype=bool)
    fixed_mask[seed_mask] = True
    # --- Fast Sweeping Method ---
    # Helper for upwind update at (i,j)
    def local_update(i, j):
        if not update_mask[i, j] or fixed_mask[i, j]:
            return u[i, j]
        # Neighbors: treat out-of-bounds as inf (state-constraint)
        ux_list = []
        uy_list = []
        # X direction
        if i > 0 and update_mask[i-1, j]:
            ux_list.append(u[i-1, j])
        else:
            ux_list.append(np.inf)
        if i < Nx-1 and update_mask[i+1, j]:
            ux_list.append(u[i+1, j])
        else:
            ux_list.append(np.inf)
        # Y direction
        if j > 0 and update_mask[i, j-1]:
            uy_list.append(u[i, j-1])
        else:
            uy_list.append(np.inf)
        if j < Ny-1 and update_mask[i, j+1]:
            uy_list.append(u[i, j+1])
        else:
            uy_list.append(np.inf)
        # Upwind: take min in each direction
        ux_min = min(ux_list)
        uy_min = min(uy_list)
        # Second-order upwind: try to use second neighbor if possible
        # (Fallback to first-order if not enough neighbors)
        # X direction
        if ux_min != np.inf:
            if ux_list[0] < ux_list[1] and i > 1 and update_mask[i-2, j]:
                ux2 = u[i-2, j]
                ux_min = (4*ux_list[0] - ux2) / 3
            elif ux_list[1] < ux_list[0] and i < Nx-2 and update_mask[i+2, j]:
                ux2 = u[i+2, j]
                ux_min = (4*ux_list[1] - ux2) / 3
        # Y direction
        if uy_min != np.inf:
            if uy_list[0] < uy_list[1] and j > 1 and update_mask[i, j-2]:
                uy2 = u[i, j-2]
                uy_min = (4*uy_list[0] - uy2) / 3
            elif uy_list[1] < uy_list[0] and j < Ny-2 and update_mask[i, j+2]:
                uy2 = u[i, j+2]
                uy_min = (4*uy_list[1] - uy2) / 3
        # Solve quadratic for |grad u| = 1
        a = 0.0
        b = 0.0
        c = -1.0
        vals = []
        if ux_min != np.inf:
            vals.append((ux_min, dx))
        if uy_min != np.inf:
            vals.append((uy_min, dy))
        if len(vals) == 0:
            return u[i, j]
        # Sort so ux_min <= uy_min
        vals = sorted(vals, key=lambda t: t[0])
        if len(vals) == 2 and abs(vals[0][0] - vals[1][0]) <= max(dx, dy):
            # Both directions contribute
            a = 1.0/dx**2 + 1.0/dy**2
            b = -2.0*(vals[0][0]/dx**2 + vals[1][0]/dy**2)
            c = (vals[0][0]**2)/dx**2 + (vals[1][0]**2)/dy**2 - 1.0
            disc = b**2 - 4*a*c
            if disc < 0:
                # Fallback to one-sided
                t = min(vals[0][0] + vals[0][1], vals[1][0] + vals[1][1])
            else:
                t = (-b + np.sqrt(disc)) / (2*a)
        else:
            # Only one direction available
            t = vals[0][0] + vals[0][1]
        # Only accept if t > current value
        return min(u[i, j], t)
    # Sweeping orderings
    orderings = [
        (range(Nx), range(Ny)),
        (range(Nx-1, -1, -1), range(Ny)),
        (range(Nx), range(Ny-1, -1, -1)),
        (range(Nx-1, -1, -1), range(Ny-1, -1, -1)),
    ]
    max_iter = 200
    tol = 1e-6
    for sweep in range(max_iter):
        u_old = u.copy()
        for i_range, j_range in orderings:
            for i in i_range:
                for j in j_range:
                    u[i, j] = local_update(i, j)
        # Enforce fixed seed
        u[fixed_mask] = 0.0
        # Enforce obstacle: keep inf inside
        u[obstacle_mask] = np.inf
        # Convergence check (ignore inf)
        diff = np.abs(u - u_old)
        diff = diff[update_mask & (~fixed_mask) & (~obstacle_mask)]
        max_diff = np.max(diff) if diff.size > 0 else 0.0
        if max_diff < tol:
            break
    # --- Residual computation ---
    # Compute residual: |grad u| - 1 (finite difference, upwind)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not update_mask[i, j] or fixed_mask[i, j] or np.isinf(u[i, j]):
                residual[i, j] = 0.0
                continue
            # Upwind differences
            ux_b = (u[i, j] - u[i-1, j])/dx if i > 0 else 0.0
            ux_f = (u[i+1, j] - u[i, j])/dx if i < Nx-1 else 0.0
            ux = max(ux_b, -ux_f, 0.0)
            uy_b = (u[i, j] - u[i, j-1])/dy if j > 0 else 0.0
            uy_f = (u[i, j+1] - u[i, j])/dy if j < Ny-1 else 0.0
            uy = max(uy_b, -uy_f, 0.0)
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
    # For steady problems, t = [0.0]
    t_array = np.array([0.0])
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
