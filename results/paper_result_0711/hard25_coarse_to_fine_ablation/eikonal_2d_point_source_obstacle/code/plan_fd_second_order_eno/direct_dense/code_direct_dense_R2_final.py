import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    # Grid size from plan or defaults
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 101)
    Ny = spatial.get("Ny", 101)
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Obstacle mask: disk at (0.5,0.5) radius 0.15 ---
    obstacle = domain.get("excluded_region", {})
    obs_type = obstacle.get("type", "disk")
    obs_center = obstacle.get("center", [0.5, 0.5])
    obs_radius = obstacle.get("radius", 0.15)
    obs_mask = np.zeros((Nx, Ny), dtype=bool)
    if obs_type == "disk":
        obs_mask = ((X - obs_center[0])**2 + (Y - obs_center[1])**2) < (obs_radius**2)

    # --- Seed point: Dirichlet at (0.1,0.1) ---
    seed = pde_spec.get("boundary_conditions", {}).get("values", {}).get("Dirichlet_seed", {})
    seed_loc = seed.get("location", [0.1, 0.1])
    # Find nearest grid node to seed
    seed_ix = np.argmin(np.abs(x - seed_loc[0]))
    seed_iy = np.argmin(np.abs(y - seed_loc[1]))
    # Optionally, seed a small ball around the point (for robustness)
    seed_radius = max(dx, dy) * 1.5
    seed_mask = ((X - seed_loc[0])**2 + (Y - seed_loc[1])**2) <= (seed_radius**2)

    # --- State-constraint boundaries: impenetrable ---
    # Outer boundary: characteristics cannot exit; treat as state-constraint (do not update u at boundary)
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True

    # --- Total mask for points to be held fixed ---
    fixed_mask = obs_mask | boundary_mask | seed_mask

    # --- Initialize u ---
    # Large value everywhere except seed
    u = np.full((Nx, Ny), 1e6, dtype=float)
    u[seed_mask] = 0.0
    # Obstacle: set to nan or large value (will not be updated)
    u[obs_mask] = np.nan

    # --- ENO upwind finite difference for Eikonal |grad u| = 1 ---
    # We'll use the Godunov upwind scheme (robust, monotone, 2nd order ENO fallback)
    # See Sethian's Fast Marching/Upwind methods for reference

    max_iter = plan.get("time_stepping", {}).get("extra_parameters", {}).get("max_iterations", 2000)
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-7)

    def upwind_grad(u, i, j):
        # Compute one-sided differences (ENO2 fallback: use min/max of neighbors)
        ux_minus = (u[i, j] - u[i-1, j]) / dx if i > 0 else 1e6
        ux_plus  = (u[i+1, j] - u[i, j]) / dx if i < Nx-1 else 1e6
        uy_minus = (u[i, j] - u[i, j-1]) / dy if j > 0 else 1e6
        uy_plus  = (u[i, j+1] - u[i, j]) / dy if j < Ny-1 else 1e6
        # For ENO2, use min of backward/forward for upwinding
        a = min(ux_minus, 0.0)**2 + max(ux_plus, 0.0)**2
        b = min(uy_minus, 0.0)**2 + max(uy_plus, 0.0)**2
        return np.sqrt(a + b)

    # For vectorized Godunov update
    def godunov_update(u):
        # Pad with large values for boundaries
        u_pad = np.pad(u, ((1,1),(1,1)), mode='constant', constant_values=1e6)
        # Compute upwind differences
        ux_minus = (u - u_pad[:-2,1:-1]) / dx
        ux_plus  = (u_pad[2:,1:-1] - u) / dx
        uy_minus = (u - u_pad[1:-1,:-2]) / dy
        uy_plus  = (u_pad[1:-1,2:] - u) / dy
        # Only consider neighbors not in obstacle
        ux_minus[ np.isnan(u_pad[:-2,1:-1]) ] = 1e6
        ux_plus[  np.isnan(u_pad[2:,1:-1]) ] = 1e6
        uy_minus[ np.isnan(u_pad[1:-1,:-2]) ] = 1e6
        uy_plus[  np.isnan(u_pad[1:-1,2:]) ] = 1e6
        # Godunov upwind: take min of backward/forward for each direction
        a = np.minimum(ux_minus, 0.0)**2 + np.maximum(ux_plus, 0.0)**2
        b = np.minimum(uy_minus, 0.0)**2 + np.maximum(uy_plus, 0.0)**2
        grad_mag = np.sqrt(a + b)
        return grad_mag

    # --- Iterative nonlinear solver (fixed-point) ---
    # Use fast sweeping method for monotone update
    u_new = u.copy()
    for sweep in range(max_iter):
        u_old = u_new.copy()
        # Sweep in four directions for fast convergence
        for i_range in [range(1,Nx-1), range(Nx-2,0,-1)]:
            for j_range in [range(1,Ny-1), range(Ny-2,0,-1)]:
                for i in i_range:
                    for j in j_range:
                        if fixed_mask[i,j]:
                            continue
                        # Neighbors, skip obstacle
                        ux_list = []
                        if not np.isnan(u_new[i-1,j]):
                            ux_list.append(u_new[i-1,j])
                        if not np.isnan(u_new[i+1,j]):
                            ux_list.append(u_new[i+1,j])
                        uy_list = []
                        if not np.isnan(u_new[i,j-1]):
                            uy_list.append(u_new[i,j-1])
                        if not np.isnan(u_new[i,j+1]):
                            uy_list.append(u_new[i,j+1])
                        if len(ux_list)==0 or len(uy_list)==0:
                            continue
                        ux_min = min(ux_list)
                        uy_min = min(uy_list)
                        # Solve quadratic: ((u - ux_min)/dx)^2 + ((u - uy_min)/dy)^2 = 1
                        a = 1.0/dx**2 + 1.0/dy**2
                        b = -2.0*(ux_min/dx**2 + uy_min/dy**2)
                        c = (ux_min**2)/dx**2 + (uy_min**2)/dy**2 - 1.0
                        disc = b**2 - 4*a*c
                        if disc < 0:
                            # fallback: take min+dx or min+dy
                            ustar = min(ux_min + dx, uy_min + dy)
                        else:
                            ustar = (-b + np.sqrt(disc)) / (2*a)
                        # Only update if larger than neighbors (monotonicity)
                        u_new[i,j] = max(ux_min, uy_min, ustar)
        # Enforce seed and obstacle
        u_new[seed_mask] = 0.0
        u_new[obs_mask] = np.nan
        u_new[boundary_mask] = u_new[boundary_mask]
        # Check convergence (ignore nan/obstacle)
        diff = np.nanmax(np.abs(u_new - u_old))
        if diff < tol:
            break

    u = u_new.copy()
    # Set obstacle to large value for output (not nan)
    u[np.isnan(u)] = 1e6

    # --- Residual computation ---
    # Residual: |grad u| - 1, using upwind Godunov
    grad_mag = godunov_update(u)
    residual = grad_mag - 1.0
    # Set residual to zero at fixed/obstacle points for reporting
    residual[fixed_mask] = 0.0

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Sanitize and checks ---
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
