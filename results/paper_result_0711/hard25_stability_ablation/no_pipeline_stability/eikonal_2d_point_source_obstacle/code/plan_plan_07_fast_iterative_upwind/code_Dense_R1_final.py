import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Use plan's grid_spacing if provided and consistent
    grid_spacing = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing", None)
    if grid_spacing is not None:
        # Try to match grid_spacing if possible
        dx = dy = float(grid_spacing)
        Nx = int(round((x_max - x_min) / dx)) + 1
        Ny = int(round((y_max - y_min) / dy)) + 1

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle mask ---
    # Disk exclusion: center (0.5,0.5), radius 0.15
    obs = pde_spec.get("domain", {}).get("exclusions", [])
    obs_center = (0.5, 0.5)
    obs_radius = 0.15
    for o in obs:
        if o.get("type") == "disk":
            obs_center = tuple(o.get("center", [0.5, 0.5]))
            obs_radius = float(o.get("radius", 0.15))
    obs_mask = ((X - obs_center[0])**2 + (Y - obs_center[1])**2) < (obs_radius**2)

    # --- Dirichlet seed ---
    seed_info = pde_spec.get("boundary_conditions", {}).get("values", {}).get("Dirichlet_seed", {})
    seed_loc = seed_info.get("location", [0.1, 0.1])
    seed_value = seed_info.get("value", 0.0)
    # Find nearest grid node to seed
    seed_x, seed_y = seed_loc
    seed_ix = np.argmin(np.abs(x - seed_x))
    seed_iy = np.argmin(np.abs(y - seed_y))
    # Optionally, use a small seed ball if desired (here, just one node for simplicity)
    seed_mask = np.zeros((Nx, Ny), dtype=bool)
    seed_mask[seed_ix, seed_iy] = True

    # --- State-constraint boundaries ---
    # Outer boundary: characteristics may not exit, so do not update outside domain
    # Obstacle: do not update inside obstacle

    # --- Initialization ---
    # Large value for unknowns, 0 at seed
    u = np.full((Nx, Ny), 1e6, dtype=float)
    u[seed_mask] = seed_value
    # Mask for points that are updatable (not in obstacle, not seed)
    updatable_mask = (~obs_mask) & (~seed_mask)

    # --- Fast Iterative Method (FIM) / Fast Sweeping Method ---
    # Use first-order upwind finite differences
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("iteration_tolerance", 1e-6)
    max_iter = plan.get("time_stepping", {}).get("extra_parameters", {}).get("max_iterations", 1000)

    # Helper: upwind update at (i,j)
    def upwind_update(u, i, j):
        vals = []
        # x-direction neighbors
        if i > 0:
            vals.append(u[i-1, j])
        if i < Nx-1:
            vals.append(u[i+1, j])
        ux_min = min(vals) if vals else 1e6
        vals = []
        # y-direction neighbors
        if j > 0:
            vals.append(u[i, j-1])
        if j < Ny-1:
            vals.append(u[i, j+1])
        uy_min = min(vals) if vals else 1e6

        # Solve local quadratic: ((u - ux_min)/dx)^2 + ((u - uy_min)/dy)^2 = 1
        a = 1.0/dx**2 + 1.0/dy**2
        b = -2.0*(ux_min/dx**2 + uy_min/dy**2)
        c = (ux_min/dx)**2 + (uy_min/dy)**2 - 1.0

        disc = b**2 - 4*a*c
        if disc < 0:
            # Use one-sided update (take min + dx or dy)
            u1 = ux_min + dx
            u2 = uy_min + dy
            return min(u1, u2)
        else:
            sol = (-b + np.sqrt(disc)) / (2*a)
            return max(sol, max(ux_min, uy_min))  # Ensure causality

    # Iterative sweeping
    for it in range(max_iter):
        u_old = u.copy()
        # Sweep directions: (i,j) increasing, decreasing
        for sweep in range(4):
            if sweep == 0:
                i_range = range(Nx)
                j_range = range(Ny)
            elif sweep == 1:
                i_range = range(Nx-1, -1, -1)
                j_range = range(Ny)
            elif sweep == 2:
                i_range = range(Nx)
                j_range = range(Ny-1, -1, -1)
            else:
                i_range = range(Nx-1, -1, -1)
                j_range = range(Ny-1, -1, -1)
            for i in i_range:
                for j in j_range:
                    if updatable_mask[i, j]:
                        u_new = upwind_update(u, i, j)
                        if u_new < u[i, j]:
                            u[i, j] = u_new
        # Convergence check (ignore obstacle and seed)
        diff = np.abs(u - u_old)
        max_diff = np.max(diff[updatable_mask])
        if max_diff < tol:
            break

    # Mask out obstacle (set to large value)
    u[obs_mask] = 1e6

    # --- Residual computation ---
    # Compute |grad(u)| - 1 at each updatable grid point (finite difference)
    residual = np.zeros_like(u)
    # Forward/backward differences (upwind)
    for i in range(Nx):
        for j in range(Ny):
            if updatable_mask[i, j]:
                # x-direction
                ux_b = (u[i, j] - u[i-1, j])/dx if i > 0 else (u[i+1, j] - u[i, j])/dx
                ux_f = (u[i+1, j] - u[i, j])/dx if i < Nx-1 else (u[i, j] - u[i-1, j])/dx
                ux = min(abs(ux_b), abs(ux_f))
                # y-direction
                uy_b = (u[i, j] - u[i, j-1])/dy if j > 0 else (u[i, j+1] - u[i, j])/dy
                uy_f = (u[i, j+1] - u[i, j])/dy if j < Ny-1 else (u[i, j] - u[i, j-1])/dy
                uy = min(abs(uy_b), abs(uy_f))
                residual[i, j] = np.sqrt(ux**2 + uy**2) - 1.0
            else:
                residual[i, j] = 0.0

    # Set residual to 0 at obstacle and seed
    residual[obs_mask] = 0.0
    residual[seed_mask] = 0.0

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
