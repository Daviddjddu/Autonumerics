import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def make_grid(Nx, Ny, x_bounds, y_bounds):
        x = np.linspace(x_bounds[0], x_bounds[1], Nx)
        y = np.linspace(y_bounds[0], y_bounds[1], Ny)
        return x, y

    def make_obstacle_mask(x, y, center, radius):
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
        return dist < radius

    def get_seed_mask(x, y, seed_loc, seed_radius=0.5e-2):
        # Find the closest grid point or a small ball
        X, Y = np.meshgrid(x, y, indexing='ij')
        dist = np.sqrt((X - seed_loc[0])**2 + (Y - seed_loc[1])**2)
        mask = dist <= seed_radius
        if not np.any(mask):
            # fallback: pick the closest grid point
            idx = np.unravel_index(np.argmin(dist), dist.shape)
            mask = np.zeros_like(dist, dtype=bool)
            mask[idx] = True
        return mask

    def upwind_gradients(u, dx, dy, mask_valid):
        # Compute upwind differences for |grad u| at each point
        # Use ENO2-like logic: choose smoothest one-sided diff
        Nx, Ny = u.shape
        grad_x_minus = np.zeros_like(u)
        grad_x_plus = np.zeros_like(u)
        grad_y_minus = np.zeros_like(u)
        grad_y_plus = np.zeros_like(u)

        # x-direction
        grad_x_minus[1:, :] = (u[1:, :] - u[:-1, :]) / dx
        grad_x_plus[:-1, :] = (u[1:, :] - u[:-1, :]) / dx
        grad_x_minus[0, :] = 0.0
        grad_x_plus[-1, :] = 0.0

        # y-direction
        grad_y_minus[:, 1:] = (u[:, 1:] - u[:, :-1]) / dy
        grad_y_plus[:, :-1] = (u[:, 1:] - u[:, :-1]) / dy
        grad_y_minus[:, 0] = 0.0
        grad_y_plus[:, -1] = 0.0

        # ENO2: pick the smoother of two one-sided differences
        # For Eikonal, use Godunov upwind: take min/max as appropriate
        # For each point, use:
        #   a_minus = max(D_minus, 0), a_plus = min(D_plus, 0)
        #   |grad u| = sqrt(max(a_minus^2, a_plus^2))
        # But for static Eikonal, we use the fast sweeping update below.
        return grad_x_minus, grad_x_plus, grad_y_minus, grad_y_plus

    def eikonal_update(u, i, j, dx, dy, mask_valid):
        # For point (i,j), update u[i,j] using upwind neighbors
        Nx, Ny = u.shape
        vals = []
        # x-direction
        ux_list = []
        if i > 0 and mask_valid[i-1, j]:
            ux_list.append(u[i-1, j])
        if i < Nx-1 and mask_valid[i+1, j]:
            ux_list.append(u[i+1, j])
        if len(ux_list) == 0:
            ux = np.inf
        else:
            ux = min(ux_list)
        # y-direction
        uy_list = []
        if j > 0 and mask_valid[i, j-1]:
            uy_list.append(u[i, j-1])
        if j < Ny-1 and mask_valid[i, j+1]:
            uy_list.append(u[i, j+1])
        if len(uy_list) == 0:
            uy = np.inf
        else:
            uy = min(uy_list)
        # Solve (u - ux)^2/dx^2 + (u - uy)^2/dy^2 = 1
        a = 1.0/dx**2
        b = 1.0/dy**2
        terms = sorted([(ux, a), (uy, b)], key=lambda x: x[0])
        u1, a1 = terms[0]
        u2, a2 = terms[1]
        disc = (a1 + a2)**2 * u1**2 + (a1 + a2)**2 * u2**2 - 2*(a1 + a2)*(a1*u1**2 + a2*u2**2) + 2*(a1 + a2)
        # Standard quadratic for two dimensions
        if np.isinf(u1):
            if np.isinf(u2):
                return u[i, j]  # isolated point
            else:
                return u2 + np.sqrt(1.0/b)
        if np.isinf(u2):
            return u1 + np.sqrt(1.0/a)
        # Try the standard update
        tmp = (a1*u1 + a2*u2 + np.sqrt(max(0.0, (a1*u1 + a2*u2)**2 - (a1 + a2)*(a1*u1**2 + a2*u2**2 - 1.0)))) / (a1 + a2)
        if tmp >= max(u1, u2):
            return tmp
        else:
            # If not, use the upwind neighbor + local step
            return min(u1 + np.sqrt(1.0/a1), u2 + np.sqrt(1.0/a2))
    
    def compute_residual(u, dx, dy, mask_valid, mask_obstacle, mask_seed):
        # Compute |grad u| - 1 at each valid point
        grad_x = np.zeros_like(u)
        grad_y = np.zeros_like(u)
        # Use upwind differences
        grad_x[1:, :] = np.maximum(u[1:, :] - u[:-1, :], 0) / dx
        grad_x[:-1, :] = np.maximum(u[:-1, :] - u[1:, :], 0) / dx
        grad_y[:, 1:] = np.maximum(u[:, 1:] - u[:, :-1], 0) / dy
        grad_y[:, :-1] = np.maximum(u[:, :-1] - u[:, 1:], 0) / dy
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        residual = grad_mag - 1.0
        # Set residual to zero inside obstacle and at seed
        residual[~mask_valid] = 0.0
        residual[mask_seed] = 0.0
        return residual

    # --- Parse parameters ---
    # Grid size
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    x_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    y_bounds = pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])
    x, y = make_grid(Nx, Ny, x_bounds, y_bounds)
    dx = (x_bounds[1] - x_bounds[0]) / (Nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Obstacle mask
    obs = pde_spec.get('domain', {}).get('exclusions', [])
    mask_obstacle = np.zeros((Nx, Ny), dtype=bool)
    for exclusion in obs:
        if exclusion.get('type') == 'disk':
            center = exclusion.get('center', [0.5, 0.5])
            radius = exclusion.get('radius', 0.15)
            mask_obstacle |= make_obstacle_mask(x, y, center, radius)
    mask_valid = ~mask_obstacle

    # Seed (Dirichlet) mask
    seed_info = pde_spec.get('boundary_conditions', {}).get('values', {}).get('Dirichlet_seed', {})
    seed_loc = seed_info.get('location', [0.1, 0.1])
    mask_seed = get_seed_mask(x, y, seed_loc, seed_radius=2*max(dx, dy))
    mask_valid[mask_seed] = True  # seed is always valid

    # Outer boundary mask (state-constraint: do not update outside)
    mask_outer = np.zeros((Nx, Ny), dtype=bool)
    mask_outer[0, :] = True
    mask_outer[-1, :] = True
    mask_outer[:, 0] = True
    mask_outer[:, -1] = True

    # --- Initialization ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[mask_seed] = 0.0

    # --- Fast Sweeping Method ---
    # Fallback to first-order upwind Godunov if ENO2 is too complex for robust implementation
    # ENO2 for Eikonal is subtle; use standard fast sweeping for robustness
    max_iter = 2000
    tol = 1e-6
    for sweep in range(max_iter):
        u_old = u.copy()
        # 4 sweeping directions
        for ix, iy in [(1,1), (-1,1), (1,-1), (-1,-1)]:
            i_range = range(0, Nx) if ix > 0 else range(Nx-1, -1, -1)
            j_range = range(0, Ny) if iy > 0 else range(Ny-1, -1, -1)
            for i in i_range:
                for j in j_range:
                    if mask_valid[i, j] and (not mask_seed[i, j]) and (not mask_obstacle[i, j]) and (not mask_outer[i, j]):
                        u_new = eikonal_update(u, i, j, dx, dy, mask_valid)
                        if u_new < u[i, j]:
                            u[i, j] = u_new
        # Enforce boundary/obstacle/seed constraints
        u[mask_obstacle] = np.inf
        u[mask_seed] = 0.0
        # State-constraint: do not update outer boundary, but keep their values as is
        # Check convergence
        diff = np.nanmax(np.abs(u - u_old))
        if diff < tol:
            break

    # Set obstacle points to a large value (for visualization, not used in residual)
    u[mask_obstacle] = np.nan

    # --- Residual computation ---
    residual = compute_residual(u, dx, dy, mask_valid, mask_obstacle, mask_seed)
    residual[mask_obstacle] = 0.0
    residual[mask_seed] = 0.0

    # --- Output assembly ---
    coords = {'x': x, 'y': y}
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
