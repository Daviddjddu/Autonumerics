import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    # Grid size from plan or default
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 101)
    Ny = spatial_disc.get("Ny", 101)
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Obstacle mask (disk exclusion) ---
    obstacle = domain.get("excluded_region", {})
    obs_type = obstacle.get("type", "")
    obs_center = obstacle.get("center", [0.5, 0.5])
    obs_radius = obstacle.get("radius", 0.15)
    obs_mask = np.zeros((Nx, Ny), dtype=bool)
    if obs_type == "disk":
        obs_mask = ((X - obs_center[0])**2 + (Y - obs_center[1])**2) < (obs_radius**2)

    # --- Dirichlet seed (point source) ---
    bc = pde_spec.get("boundary_conditions", {}).get("values", {})
    seed = bc.get("Dirichlet_seed", {})
    seed_loc = seed.get("location", [0.1, 0.1])
    seed_val = seed.get("value", 0.0)
    # Find nearest grid point to seed
    seed_i = np.argmin(np.abs(x - seed_loc[0]))
    seed_j = np.argmin(np.abs(y - seed_loc[1]))
    # Use a small ball around the seed for robustness
    seed_radius = 1.5 * max(dx, dy)
    seed_mask = ((X - seed_loc[0])**2 + (Y - seed_loc[1])**2) <= (seed_radius**2)

    # --- State-constraint boundaries: treat as impenetrable ---
    # For the outer boundary, we do not allow characteristics to exit.
    # For the obstacle, we do not update inside the obstacle.

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[seed_mask] = seed_val

    # --- Mask for updatable points ---
    update_mask = ~obs_mask
    # Never update the seed points
    update_mask[seed_mask] = False

    # --- Helper: Godunov upwind finite difference for Eikonal |grad u| = 1 ---
    def local_update(i, j, u, dx, dy, obs_mask):
        # For each direction, use upwind (minimum) neighbor
        # For points adjacent to obstacle or boundary, treat obstacle as infinite
        # Returns updated value at (i,j) using Godunov's scheme (first order, robust)
        Nx, Ny = u.shape
        # x-direction
        if i > 0 and not obs_mask[i-1, j]:
            uxm1 = u[i-1, j]
        else:
            uxm1 = np.inf
        if i < Nx-1 and not obs_mask[i+1, j]:
            uxp1 = u[i+1, j]
        else:
            uxp1 = np.inf
        # y-direction
        if j > 0 and not obs_mask[i, j-1]:
            uym1 = u[i, j-1]
        else:
            uym1 = np.inf
        if j < Ny-1 and not obs_mask[i, j+1]:
            uyp1 = u[i, j+1]
        else:
            uyp1 = np.inf

        a = min(uxm1, uxp1)
        b = min(uym1, uyp1)

        # Only use neighbors with finite values
        vals = []
        if np.isfinite(a):
            vals.append(('x', a))
        if np.isfinite(b):
            vals.append(('y', b))
        if len(vals) == 0:
            return u[i, j]  # No update possible

        # Godunov update for |grad u| = 1 (first order, robust)
        # Solve (u - a)^2/dx^2 + (u - b)^2/dy^2 = 1
        if len(vals) == 2:
            a, b = vals[0][1], vals[1][1]
            dx2, dy2 = dx*dx, dy*dy
            tmp = (a*dy2 + b*dx2)
            disc = tmp**2 - (dx2 + dy2)*(a**2*dy2 + b**2*dx2 - dx2*dy2)
            if disc >= 0:
                u_new = (tmp + np.sqrt(disc)) / (dx2 + dy2)
                if u_new > max(a, b):
                    return u_new
            # Fallback to one-sided
        # Try x only
        if np.isfinite(a):
            u_new_x = a + dx
        else:
            u_new_x = np.inf
        # Try y only
        if np.isfinite(b):
            u_new_y = b + dy
        else:
            u_new_y = np.inf
        return min(u_new_x, u_new_y, u[i, j])

    # --- Iterative nonlinear solver (fixed point, robust, with monotonicity safeguard) ---
    max_iter = plan.get("time_stepping", {}).get("extra_parameters", {}).get("max_iterations", 2000)
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-7)
    # To avoid instability, use only first-order Godunov update and monotonicity
    for it in range(max_iter):
        u_old = u.copy()
        # Sweep in four directions (to improve convergence, like fast sweeping)
        for sweep in range(4):
            if sweep == 0:
                i_range = range(1, Nx-1)
                j_range = range(1, Ny-1)
            elif sweep == 1:
                i_range = range(Nx-2, 0, -1)
                j_range = range(1, Ny-1)
            elif sweep == 2:
                i_range = range(1, Nx-1)
                j_range = range(Ny-2, 0, -1)
            else:
                i_range = range(Nx-2, 0, -1)
                j_range = range(Ny-2, 0, -1)
            for i in i_range:
                for j in j_range:
                    if update_mask[i, j]:
                        u_new = local_update(i, j, u, dx, dy, obs_mask)
                        # Monotonicity safeguard: only allow decrease
                        if u_new < u[i, j]:
                            u[i, j] = u_new
        # Enforce seed value
        u[seed_mask] = seed_val
        # Enforce obstacle: keep as inf
        u[obs_mask] = np.inf
        # Convergence check (ignore infs)
        diff = np.abs(u - u_old)
        diff = diff[np.isfinite(diff)]
        max_diff = np.max(diff) if diff.size > 0 else 0.0
        if max_diff < tol:
            break

    # --- Residual computation ---
    # Compute |grad u| - 1 at each point (finite difference, upwind)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if obs_mask[i, j] or seed_mask[i, j]:
                residual[i, j] = 0.0
                continue
            # Upwind differences
            ux_minus = (u[i, j] - u[i-1, j])/dx if i > 0 and not obs_mask[i-1, j] else 0.0
            ux_plus  = (u[i+1, j] - u[i, j])/dx if i < Nx-1 and not obs_mask[i+1, j] else 0.0
            uy_minus = (u[i, j] - u[i, j-1])/dy if j > 0 and not obs_mask[i, j-1] else 0.0
            uy_plus  = (u[i, j+1] - u[i, j])/dy if j < Ny-1 and not obs_mask[i, j+1] else 0.0
            # Take max(0, backward), min(0, forward) for upwind
            ux = max(ux_minus, -ux_plus, 0.0)
            uy = max(uy_minus, -uy_plus, 0.0)
            grad_mag = np.sqrt(ux**2 + uy**2)
            residual[i, j] = grad_mag - 1.0

    # --- Output time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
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