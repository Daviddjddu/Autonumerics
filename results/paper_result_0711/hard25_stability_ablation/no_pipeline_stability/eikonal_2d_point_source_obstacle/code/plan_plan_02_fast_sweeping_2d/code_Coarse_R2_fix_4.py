import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    y_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle mask ---
    obs_center = np.array([0.5, 0.5])
    obs_radius = 0.15
    obs_mask = ((X - obs_center[0])**2 + (Y - obs_center[1])**2) < obs_radius**2

    # --- Dirichlet seed at (0.1,0.1) ---
    seed_pt = np.array([0.1, 0.1])
    dist_to_seed = (X - seed_pt[0])**2 + (Y - seed_pt[1])**2
    seed_idx = np.unravel_index(np.argmin(dist_to_seed), X.shape)

    # --- State-constraint boundaries: do not update outside domain or inside obstacle ---
    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[seed_idx] = 0.0
    # Mask for updatable points: not obstacle, not seed
    updatable_mask = ~obs_mask
    updatable_mask[seed_idx] = False  # Seed is fixed

    # --- Fast Sweeping Method (robust, first-order upwind) ---
    # Helper: upwind update at (i,j)
    def local_update(i, j):
        if not updatable_mask[i, j]:
            return u[i, j]
        # For state-constraint: do not use neighbors inside obstacle or outside domain
        ux_list = []
        uy_list = []
        # X-direction
        if i > 0 and not obs_mask[i-1, j]:
            ux_list.append(u[i-1, j])
        if i < Nx-1 and not obs_mask[i+1, j]:
            ux_list.append(u[i+1, j])
        if len(ux_list) == 0:
            ux = np.inf
        else:
            ux = min(ux_list)
        # Y-direction
        if j > 0 and not obs_mask[i, j-1]:
            uy_list.append(u[i, j-1])
        if j < Ny-1 and not obs_mask[i, j+1]:
            uy_list.append(u[i, j+1])
        if len(uy_list) == 0:
            uy = np.inf
        else:
            uy = min(uy_list)
        # Now solve the quadratic equation for |grad u| = 1
        # For square grid, dx = dy
        h = dx  # Assume dx == dy (grid is square)
        vals = sorted([ux, uy])
        u1, u2 = vals[0], vals[1]
        # If difference > h, use one-sided
        if np.isinf(u1):
            u_new = u2 + h if not np.isinf(u2) else u[i, j]
        elif np.isinf(u2):
            u_new = u1 + h
        elif abs(u1 - u2) >= h:
            u_new = min(u1, u2) + h
        else:
            # Solve (u_new - u1)^2 + (u_new - u2)^2 = h^2
            # => 2*u_new^2 - 2*u_new*(u1+u2) + (u1^2 + u2^2 - h^2) = 0
            # => u_new = (u1 + u2 + sqrt(2*h^2 - (u1-u2)^2)) / 2
            disc = 2*h**2 - (u1 - u2)**2
            if disc < 0:
                u_new = min(u1, u2) + h
            else:
                u_new = 0.5*(u1 + u2 + np.sqrt(disc))
        # Only allow decrease (causality)
        return min(u[i, j], u_new)

    # Sweeping orderings
    sweep_orders = [
        (range(Nx), range(Ny)),
        (range(Nx-1, -1, -1), range(Ny)),
        (range(Nx), range(Ny-1, -1, -1)),
        (range(Nx-1, -1, -1), range(Ny-1, -1, -1)),
    ]

    max_iters = 4000  # Increase for robustness
    tol = 1e-6
    for sweep in range(max_iters):
        u_old = u.copy()
        for order_x, order_y in sweep_orders:
            for i in order_x:
                for j in order_y:
                    u[i, j] = local_update(i, j)
        diff = np.nanmax(np.abs(u - u_old))
        if diff < tol:
            break

    # Set obstacle points to np.nan for clarity
    u[obs_mask] = np.nan

    # --- Residual computation ---
    # Compute |grad u| - 1 at each point (finite differences, upwind)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if obs_mask[i, j] or (i == 0 or i == Nx-1 or j == 0 or j == Ny-1):
                residual[i, j] = 0.0
                continue
            # Upwind differences
            dxm = np.inf
            dym = np.inf
            # x-direction
            if i > 0 and not obs_mask[i-1, j]:
                dxm = (u[i, j] - u[i-1, j]) / dx
            elif i+1 < Nx and not obs_mask[i+1, j]:
                dxm = (u[i+1, j] - u[i, j]) / dx
            else:
                dxm = 0.0
            # y-direction
            if j > 0 and not obs_mask[i, j-1]:
                dym = (u[i, j] - u[i, j-1]) / dy
            elif j+1 < Ny and not obs_mask[i, j+1]:
                dym = (u[i, j+1] - u[i, j]) / dy
            else:
                dym = 0.0
            # Only use non-inf values
            dxm = dxm if np.isfinite(dxm) else 0.0
            dym = dym if np.isfinite(dym) else 0.0
            grad_mag = np.sqrt(max(dxm, 0.0)**2 + max(dym, 0.0)**2)
            residual[i, j] = grad_mag - 1.0
    # Set residual to 0 in obstacle and at seed
    residual[obs_mask] = 0.0
    residual[seed_idx] = 0.0

    # --- Output ---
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