import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_grid(Nx, Ny, x_bounds, y_bounds):
        x = np.linspace(x_bounds[0], x_bounds[1], Nx)
        y = np.linspace(y_bounds[0], y_bounds[1], Ny)
        return x, y

    def disk_mask(x, y, center, radius):
        # Returns a boolean mask: True if inside the disk (obstacle), False otherwise
        X, Y = np.meshgrid(x, y, indexing='ij')
        return ((X - center[0])**2 + (Y - center[1])**2) < radius**2

    def seed_mask(x, y, seed_loc, seed_radius):
        # Returns a boolean mask: True if inside the seed ball, False otherwise
        X, Y = np.meshgrid(x, y, indexing='ij')
        return ((X - seed_loc[0])**2 + (Y - seed_loc[1])**2) < seed_radius**2

    def upwind_gradients(u, dx, dy, mask_valid):
        # Computes upwind finite differences for |grad u| at each point
        # Returns |grad u| array, using one-sided differences
        Nx, Ny = u.shape
        grad_u = np.zeros_like(u)
        # Pad u with np.inf outside valid region for upwinding
        u_pad = np.full((Nx+2, Ny+2), np.inf)
        mask_pad = np.zeros((Nx+2, Ny+2), dtype=bool)
        u_pad[1:-1,1:-1] = u
        mask_pad[1:-1,1:-1] = mask_valid
        # For each point, use upwind differences (Godunov's scheme)
        for i in range(Nx):
            for j in range(Ny):
                if not mask_valid[i,j]:
                    grad_u[i,j] = 0.0
                    continue
                ux_minus = u[i,j] - u[i-1,j] if i > 0 and mask_valid[i-1,j] else np.inf
                ux_plus  = u[i+1,j] - u[i,j] if i < Nx-1 and mask_valid[i+1,j] else np.inf
                uy_minus = u[i,j] - u[i,j-1] if j > 0 and mask_valid[i,j-1] else np.inf
                uy_plus  = u[i,j+1] - u[i,j] if j < Ny-1 and mask_valid[i,j+1] else np.inf
                dxm = min(ux_minus/dx if ux_minus != np.inf else np.inf, 0)
                dxp = max(ux_plus/dx if ux_plus != np.inf else -np.inf, 0)
                dym = min(uy_minus/dy if uy_minus != np.inf else np.inf, 0)
                dyp = max(uy_plus/dy if uy_plus != np.inf else -np.inf, 0)
                # Godunov's scheme: take max of negative part of backward, positive part of forward
                dx_up = max(abs(dxm), abs(dxp))
                dy_up = max(abs(dym), abs(dyp))
                grad_u[i,j] = np.sqrt(dx_up**2 + dy_up**2)
        return grad_u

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
    # For memory safety, cap at 201x201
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
    # Represent seed as a small ball of radius 1.5*dx
    seed_radius = 1.5 * max(dx, dy)
    mask_seed = seed_mask(x, y, seed_loc, seed_radius)
    # If no grid point is in the seed, pick the nearest grid point
    if not np.any(mask_seed):
        dist = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
        i0, j0 = np.unravel_index(np.argmin(dist), dist.shape)
        mask_seed = np.zeros_like(X, dtype=bool)
        mask_seed[i0, j0] = True

    # --- State-constraint boundaries: outer square and obstacle ---
    # For the outer boundary, characteristics cannot exit: treat as state-constraint (do not update outside)
    mask_outer = np.zeros_like(X, dtype=bool)
    mask_outer[0,:] = True
    mask_outer[-1,:] = True
    mask_outer[:,0] = True
    mask_outer[:,-1] = True

    # --- Initialization ---
    u = np.full((Nx, Ny), np.inf)
    u[mask_seed] = seed_value
    # For obstacle, set u = np.inf (never updated)
    u[mask_obstacle] = np.inf

    # --- Fast Marching/Fast Sweeping method ---
    # Fallback: Use Fast Sweeping (Zhao 2005) with upwind finite differences
    # Only update points in mask_valid and not in mask_seed or mask_obstacle

    # Helper: get neighbors in sweep order
    sweep_orders = [
        (range(Nx), range(Ny)),           # i+, j+
        (range(Nx-1,-1,-1), range(Ny)),   # i-, j+
        (range(Nx), range(Ny-1,-1,-1)),   # i+, j-
        (range(Nx-1,-1,-1), range(Ny-1,-1,-1)), # i-, j-
    ]

    def update_point(i, j, u, mask_valid, mask_seed, dx, dy):
        if not mask_valid[i,j] or mask_seed[i,j]:
            return u[i,j]
        # Upwind neighbors
        ux_list = []
        if i > 0 and mask_valid[i-1,j]:
            ux_list.append(u[i-1,j])
        if i < Nx-1 and mask_valid[i+1,j]:
            ux_list.append(u[i+1,j])
        if len(ux_list) == 0:
            ux = np.inf
        else:
            ux = min(ux_list)
        uy_list = []
        if j > 0 and mask_valid[i,j-1]:
            uy_list.append(u[i,j-1])
        if j < Ny-1 and mask_valid[i,j+1]:
            uy_list.append(u[i,j+1])
        if len(uy_list) == 0:
            uy = np.inf
        else:
            uy = min(uy_list)
        # Solve quadratic: ((u - ux)/dx)^2 + ((u - uy)/dy)^2 = 1
        # See Sethian's book for details
        a = 1.0/dx**2 + 1.0/dy**2
        b = -2*(ux/dx**2 + uy/dy**2)
        c = (ux**2)/dx**2 + (uy**2)/dy**2 - 1.0
        disc = b**2 - 4*a*c
        if disc < 0:
            # Use one-sided update
            u_new = min(ux + dx, uy + dy)
        else:
            u_new = (-b + np.sqrt(disc))/(2*a)
            # Only accept if greater than both ux and uy
            if u_new < max(ux, uy):
                u_new = min(ux + dx, uy + dy)
        # Do not update if on boundary or obstacle or seed
        return min(u[i,j], u_new)

    max_iter = 2000
    tol = 1e-6
    for sweep in range(max_iter):
        u_old = u.copy()
        for order in sweep_orders:
            for i in order[0]:
                for j in order[1]:
                    if mask_outer[i,j] or mask_obstacle[i,j] or mask_seed[i,j]:
                        continue
                    u[i,j] = update_point(i, j, u, mask_valid, mask_seed, dx, dy)
        # Enforce seed and obstacle values
        u[mask_seed] = seed_value
        u[mask_obstacle] = np.inf
        # Convergence check (ignore infs)
        diff = np.abs(u - u_old)
        diff = diff[np.isfinite(diff)]
        max_diff = np.max(diff) if diff.size > 0 else 0.0
        if max_diff < tol:
            break

    # --- Compute residual ---
    # Residual: |grad u| - 1 in valid domain, 0 elsewhere
    grad_u = np.zeros_like(u)
    # Use upwind differences for residual
    for i in range(Nx):
        for j in range(Ny):
            if not mask_valid[i,j] or mask_seed[i,j] or mask_obstacle[i,j]:
                grad_u[i,j] = 0.0
                continue
            # Upwind in x
            ux_minus = u[i,j] - u[i-1,j] if i > 0 and mask_valid[i-1,j] else np.inf
            ux_plus  = u[i+1,j] - u[i,j] if i < Nx-1 and mask_valid[i+1,j] else np.inf
            dxm = ux_minus/dx if ux_minus != np.inf else np.inf
            dxp = ux_plus/dx if ux_plus != np.inf else np.inf
            dx_up = min(dxm, 0.0) if dxm != np.inf else 0.0
            dx_up = max(abs(dx_up), max(dxp, 0.0) if dxp != np.inf else 0.0)
            # Upwind in y
            uy_minus = u[i,j] - u[i,j-1] if j > 0 and mask_valid[i,j-1] else np.inf
            uy_plus  = u[i,j+1] - u[i,j] if j < Ny-1 and mask_valid[i,j+1] else np.inf
            dym = uy_minus/dy if uy_minus != np.inf else np.inf
            dyp = uy_plus/dy if uy_plus != np.inf else np.inf
            dy_up = min(dym, 0.0) if dym != np.inf else 0.0
            dy_up = max(abs(dy_up), max(dyp, 0.0) if dyp != np.inf else 0.0)
            grad_u[i,j] = np.sqrt(dx_up**2 + dy_up**2)
    residual = np.zeros_like(u)
    residual[mask_valid] = grad_u[mask_valid] - 1.0
    residual[~mask_valid] = 0.0

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Static PDE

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
