import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse domain and grid ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Obstacle mask ---
    excl = pde_spec.get("domain", {}).get("excluded_region", {})
    if excl.get("type", "") == "disk":
        cx, cy = excl.get("center", [0.5, 0.5])
        r = excl.get("radius", 0.15)
        obstacle_mask = ((X - cx) ** 2 + (Y - cy) ** 2) < r ** 2
    else:
        obstacle_mask = np.zeros_like(X, dtype=bool)

    # --- Seed point mask ---
    seed = pde_spec.get("boundary_conditions", {}).get("values", {}).get("Dirichlet_seed", {})
    seed_x, seed_y = seed.get("location", [0.1, 0.1])
    seed_radius = 1.5 * max(dx, dy)
    seed_mask = ((X - seed_x) ** 2 + (Y - seed_y) ** 2) <= seed_radius ** 2

    # --- Outer boundary mask ---
    tol = max(dx, dy) * 1.5
    outer_mask = (np.abs(X - x_min) < tol) | (np.abs(X - x_max) < tol) | \
                 (np.abs(Y - y_min) < tol) | (np.abs(Y - y_max) < tol)

    # --- State-constraint mask: obstacle or outer boundary ---
    state_constraint_mask = obstacle_mask | outer_mask

    # --- Initialize u ---
    u = np.full((Nx, Ny), np.inf, dtype=float)
    u[seed_mask] = 0.0  # Dirichlet at seed

    # --- Fast Sweeping Method (FSM) for Eikonal equation ---
    # FSM is more robust than Fast Marching for grid-based Eikonal
    max_iter = 2000
    tol_sweep = 1e-6

    # Helper: upwind update at (i,j)
    def upwind_update(u, i, j):
        if state_constraint_mask[i, j] or seed_mask[i, j]:
            return u[i, j]
        ux_list = []
        uy_list = []
        if i > 0 and not state_constraint_mask[i-1, j]:
            ux_list.append(u[i-1, j])
        if i < Nx-1 and not state_constraint_mask[i+1, j]:
            ux_list.append(u[i+1, j])
        if len(ux_list) == 0:
            ux = np.inf
        else:
            ux = min(ux_list)
        if j > 0 and not state_constraint_mask[i, j-1]:
            uy_list.append(u[i, j-1])
        if j < Ny-1 and not state_constraint_mask[i, j+1]:
            uy_list.append(u[i, j+1])
        if len(uy_list) == 0:
            uy = np.inf
        else:
            uy = min(uy_list)
        a = 1.0 / dx ** 2
        b = 1.0 / dy ** 2
        vals = sorted([ux, uy])
        u1, u2 = vals
        # If one direction is not available, use the other
        if np.isinf(u1):
            if np.isinf(u2):
                return u[i, j]
            return u2 + (dy if ux is np.inf else dx)
        # Both directions available
        tmp = a * u1 + b * u2
        discrim = tmp ** 2 - (a + b) * (a * u1 ** 2 + b * u2 ** 2 - 1)
        if discrim < 0:
            # Use only the smallest neighbor
            return min(u1 + dx, u2 + dy)
        else:
            return (tmp + np.sqrt(discrim)) / (a + b)

    # FSM main loop: sweep in 4 directions
    for sweep_iter in range(max_iter):
        u_old = u.copy()
        # Sweep 1: i+, j+
        for i in range(Nx):
            for j in range(Ny):
                if not state_constraint_mask[i, j] and not seed_mask[i, j]:
                    u[i, j] = min(u[i, j], upwind_update(u, i, j))
        # Sweep 2: i-, j+
        for i in reversed(range(Nx)):
            for j in range(Ny):
                if not state_constraint_mask[i, j] and not seed_mask[i, j]:
                    u[i, j] = min(u[i, j], upwind_update(u, i, j))
        # Sweep 3: i+, j-
        for i in range(Nx):
            for j in reversed(range(Ny)):
                if not state_constraint_mask[i, j] and not seed_mask[i, j]:
                    u[i, j] = min(u[i, j], upwind_update(u, i, j))
        # Sweep 4: i-, j-
        for i in reversed(range(Nx)):
            for j in reversed(range(Ny)):
                if not state_constraint_mask[i, j] and not seed_mask[i, j]:
                    u[i, j] = min(u[i, j], upwind_update(u, i, j))
        diff = np.nanmax(np.abs(u - u_old))
        if diff < tol_sweep:
            break

    # Set obstacle and outer boundary to np.nan for clarity
    u[obstacle_mask] = np.nan
    u[outer_mask] = np.nan

    # --- Residual computation: |grad(u)| - 1 ---
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if obstacle_mask[i, j] or outer_mask[i, j] or seed_mask[i, j]:
                residual[i, j] = 0.0
                continue
            # Upwind in x
            ux_p = (u[i, j] - u[i-1, j]) / dx if i > 0 and not np.isnan(u[i-1, j]) else 0.0
            ux_m = (u[i+1, j] - u[i, j]) / dx if i < Nx-1 and not np.isnan(u[i+1, j]) else 0.0
            if ux_p > 0:
                ux = ux_p
            elif ux_m < 0:
                ux = -ux_m
            else:
                ux = 0.0
            # Upwind in y
            uy_p = (u[i, j] - u[i, j-1]) / dy if j > 0 and not np.isnan(u[i, j-1]) else 0.0
            uy_m = (u[i, j+1] - u[i, j]) / dy if j < Ny-1 and not np.isnan(u[i, j+1]) else 0.0
            if uy_p > 0:
                uy = uy_p
            elif uy_m < 0:
                uy = -uy_m
            else:
                uy = 0.0
            grad_mag = np.sqrt(ux**2 + uy**2)
            residual[i, j] = grad_mag - 1.0

    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    t_array = np.array([0.0])
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }