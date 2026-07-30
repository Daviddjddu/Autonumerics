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

    # --- Fast Sweeping Method (robust version, no sqrt of negative) ---
    # Only update points in mask_valid and not in mask_seed or mask_obstacle

    sweep_orders = [
        (range(Nx), range(Ny)),           # i+, j+
        (range(Nx-1, -1, -1), range(Ny)),   # i-, j+
        (range(Nx), range(Ny-1, -1, -1)),   # i+, j-
        (range(Nx-1, -1, -1), range(Ny-1, -1, -1)), # i-, j-
    ]

    def update_point(i, j, u, mask_valid, mask_seed, dx, dy):
        if not mask_valid[i, j] or mask_seed[i, j]:
            return u[i, j]
        # Upwind neighbors
        ux_list = []
        if i > 0 and mask_valid[i-1, j]:
            ux_list.append(u[i-1, j])
        if i < Nx-1 and mask_valid[i+1, j]:
            ux_list.append(u[i+1, j])
        ux = min(ux_list) if ux_list else np.inf

        uy_list = []
        if j > 0 and mask_valid[i, j-1]:
            uy_list.append(u[i, j-1])
        if j < Ny-1 and mask_valid[i, j+1]:
            uy_list.append(u[i, j+1])
        uy = min(uy_list) if uy_list else np.inf

        # Robust upwind update for Eikonal equation
        # ((u - ux)/dx)^2 + ((u - uy)/dy)^2 = 1
        # See Sethian's Fast Sweeping Method for Eikonal
        a, b = ux, uy
        dx2, dy2 = dx*dx, dy*dy

        vals = []
        if not np.isinf(a):
            vals.append((a, dx))
        if not np.isinf(b):
            vals.append((b, dy))
        if len(vals) == 0:
            return u[i, j]
        elif len(vals) == 1:
            # Only one neighbor available
            u_new = vals[0][0] + vals[0][1]
            return min(u[i, j], u_new)
        else:
            a1, d1 = vals[0]
            a2, d2 = vals[1]
            # Solve quadratic: ((u - a1)/d1)^2 + ((u - a2)/d2)^2 = 1
            # u^2 * (1/d1^2 + 1/d2^2) - 2u*(a1/d1^2 + a2/d2^2) + (a1^2/d1^2 + a2^2/d2^2 - 1) = 0
            aa = 1.0/d1**2 + 1.0/d2**2
            bb = -2*(a1/d1**2 + a2/d2**2)
            cc = (a1**2)/d1**2 + (a2**2)/d2**2 - 1.0
            disc = bb**2 - 4*aa*cc
            if disc < 0:
                # fallback to one-sided
                u_new = min(a1 + d1, a2 + d2)
                return min(u[i, j], u_new)
            else:
                sqrt_disc = np.sqrt(disc)
                u_candidate = (-bb + sqrt_disc) / (2*aa)
                # Only accept if u_candidate >= max(a1, a2)
                if u_candidate >= max(a1, a2):
                    u_new = u_candidate
                else:
                    u_new = min(a1 + d1, a2 + d2)
                return min(u[i, j], u_new)

    max_iter = 10000
    tol = 1e-6
    for sweep in range(max_iter):
        u_old = u.copy()
        for order in sweep_orders:
            for i in order[0]:
                for j in order[1]:
                    if mask_outer[i, j] or mask_obstacle[i, j] or mask_seed[i, j]:
                        continue
                    u[i, j] = update_point(i, j, u, mask_valid, mask_seed, dx, dy)
        u[mask_seed] = seed_value
        u[mask_obstacle] = np.inf
        diff = np.abs(u - u_old)
        diff = diff[np.isfinite(diff)]
        max_diff = np.max(diff) if diff.size > 0 else 0.0
        if max_diff < tol:
            break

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