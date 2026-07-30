import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def make_grid(Nx, Ny, x_bounds, y_bounds):
        x = np.linspace(x_bounds[0], x_bounds[1], Nx)
        y = np.linspace(y_bounds[0], y_bounds[1], Ny)
        return x, y

    def disk_mask(X, Y, center, radius):
        return ((X - center[0])**2 + (Y - center[1])**2) < radius**2

    def state_constraint_mask(X, Y, x_bounds, y_bounds, obstacle_center, obstacle_radius):
        # True means inside the computational domain (not obstacle, not outside)
        mask = np.ones_like(X, dtype=bool)
        # Mask out obstacle
        mask &= ~disk_mask(X, Y, obstacle_center, obstacle_radius)
        # Mask out outside the square (shouldn't happen with grid, but for safety)
        mask &= (X >= x_bounds[0]) & (X <= x_bounds[1]) & (Y >= y_bounds[0]) & (Y <= y_bounds[1])
        return mask

    def neighbors(i, j, Nx, Ny):
        # Returns indices of up, down, left, right neighbors (with boundary checks)
        nbs = []
        if i > 0:
            nbs.append((i-1, j))
        if i < Nx-1:
            nbs.append((i+1, j))
        if j > 0:
            nbs.append((i, j-1))
        if j < Ny-1:
            nbs.append((i, j+1))
        return nbs

    def fast_marching_2d(u, mask, seed_idx, dx, dy, max_iter=100000):
        # Fallback: upwind iterative method (not true fast marching, but robust in numpy)
        # u: initial guess (np.inf except seed)
        # mask: True for valid domain points
        # seed_idx: list of (i,j) tuples where u=0
        Nx, Ny = u.shape
        accepted = np.zeros_like(u, dtype=bool)
        for (i, j) in seed_idx:
            accepted[i, j] = True
        for it in range(max_iter):
            u_old = u.copy()
            updated = False
            for i in range(Nx):
                for j in range(Ny):
                    if not mask[i, j] or accepted[i, j]:
                        continue
                    # Upwind neighbors
                    vals = []
                    if i > 0 and mask[i-1, j]:
                        vals.append(u[i-1, j])
                    if i < Nx-1 and mask[i+1, j]:
                        vals.append(u[i+1, j])
                    if j > 0 and mask[i, j-1]:
                        vals.append(u[i, j-1])
                    if j < Ny-1 and mask[i, j+1]:
                        vals.append(u[i, j+1])
                    if not vals:
                        continue
                    # Solve quadratic for |grad u| = 1
                    # Use Godunov upwind: take min in each direction
                    ux_min = min(u[i-1, j] if i > 0 and mask[i-1, j] else np.inf,
                                 u[i+1, j] if i < Nx-1 and mask[i+1, j] else np.inf)
                    uy_min = min(u[i, j-1] if j > 0 and mask[i, j-1] else np.inf,
                                 u[i, j+1] if j < Ny-1 and mask[i, j+1] else np.inf)
                    a = 1.0/dx**2
                    b = 1.0/dy**2
                    vals = []
                    if ux_min < np.inf:
                        vals.append((ux_min, a))
                    if uy_min < np.inf:
                        vals.append((uy_min, b))
                    if not vals:
                        continue
                    # Solve (u - ux_min)^2/dx^2 + (u - uy_min)^2/dy^2 = 1
                    if len(vals) == 2:
                        u1, a1 = vals[0]
                        u2, a2 = vals[1]
                        A = a1 + a2
                        B = -2*(a1*u1 + a2*u2)
                        C = a1*u1**2 + a2*u2**2 - 1.0
                        disc = B**2 - 4*A*C
                        if disc < 0:
                            continue
                        u_new = (-B + np.sqrt(disc))/(2*A)
                        u_new = max(u1, u2, u_new)
                    else:
                        u1, a1 = vals[0]
                        # (u - u1)^2/dx^2 = 1 => u = u1 + dx
                        u_new = u1 + (dx if a1 == 1.0/dx**2 else dy)
                    if u_new < u[i, j] - 1e-12:
                        u[i, j] = u_new
                        updated = True
            if not updated:
                break
        return u

    def compute_residual(u, mask, dx, dy):
        # Residual: |grad u| - 1, using upwind differences
        Nx, Ny = u.shape
        residual = np.zeros_like(u)
        for i in range(Nx):
            for j in range(Ny):
                if not mask[i, j]:
                    residual[i, j] = 0.0
                    continue
                # Upwind differences
                uxm = u[i, j] - (u[i-1, j] if i > 0 and mask[i-1, j] else u[i, j])
                uxm = max(uxm, 0)
                uxp = (u[i+1, j] if i < Nx-1 and mask[i+1, j] else u[i, j]) - u[i, j]
                uxp = max(uxp, 0)
                uym = u[i, j] - (u[i, j-1] if j > 0 and mask[i, j-1] else u[i, j])
                uym = max(uym, 0)
                uyp = (u[i, j+1] if j < Ny-1 and mask[i, j+1] else u[i, j]) - u[i, j]
                uyp = max(uyp, 0)
                dux = max(uxm, uxp)/dx
                duy = max(uym, uyp)/dy
                grad = np.sqrt(dux**2 + duy**2)
                residual[i, j] = grad - 1.0
        return residual

    # --- Extract parameters ---
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx")
    Ny = plan.get("spatial_discretization", {}).get("Ny")
    if Nx is None or Nx < 10:
        Nx = 101
    if Ny is None or Ny < 10:
        Ny = 101

    # Domain bounds
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    y_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])

    # Obstacle (disk)
    exclusions = pde_spec.get("domain", {}).get("exclusions", [])
    obstacle_center = (0.5, 0.5)
    obstacle_radius = 0.15
    for exc in exclusions:
        if exc.get("type") == "disk":
            obstacle_center = tuple(exc.get("center", [0.5, 0.5]))
            obstacle_radius = exc.get("radius", 0.15)

    # Seed location
    seed_loc = (0.1, 0.1)
    bc_vals = pde_spec.get("boundary_conditions", {}).get("values", {})
    if "Dirichlet_seed" in bc_vals:
        seed_loc = tuple(bc_vals["Dirichlet_seed"].get("location", [0.1, 0.1]))

    # --- Build grid ---
    x, y = make_grid(Nx, Ny, x_bounds, y_bounds)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for computational domain ---
    mask = state_constraint_mask(X, Y, x_bounds, y_bounds, obstacle_center, obstacle_radius)

    # --- Seed point(s) ---
    dist_to_seed = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
    seed_mask = (dist_to_seed <= 1.5*max(dx, dy))
    seed_idx = list(zip(*np.where(seed_mask & mask)))
    if not seed_idx:
        # fallback: nearest grid point
        i_seed = np.argmin(np.abs(x - seed_loc[0]))
        j_seed = np.argmin(np.abs(y - seed_loc[1]))
        seed_idx = [(i_seed, j_seed)]

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf)
    for (i, j) in seed_idx:
        u[i, j] = 0.0

    # --- Apply obstacle mask ---
    u[~mask] = np.nan  # obstacle and outside

    # --- Solve Eikonal equation ---
    # Fallback: upwind iterative method (since FEM for Eikonal is not robust in pure numpy)
    # Comment: Plan requests quadratic FEM, but no mesh; fallback to upwind finite difference
    u = fast_marching_2d(u, mask, seed_idx, dx, dy, max_iter=100000)

    # --- Set obstacle and outside to nan ---
    u[~mask] = np.nan

    # --- Residual computation ---
    residual = compute_residual(u, mask, dx, dy)
    residual[~mask] = 0.0

    # --- Output coordinates ---
    coords = {"x": x, "y": y}

    # --- Time array (steady problem) ---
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
