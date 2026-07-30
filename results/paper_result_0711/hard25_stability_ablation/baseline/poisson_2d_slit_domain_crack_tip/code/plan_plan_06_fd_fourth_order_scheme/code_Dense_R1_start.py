import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_boundary_u(x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        return r**0.5 * np.sin(theta / 2)

    # --- Domain and grid setup ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 37)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 37)
    order = plan.get("spatial_discretization", {}).get("order", 4)
    Nx = max(Nx, 5)
    Ny = max(Ny, 5)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for slit domain ---
    # Remove the line segment {(x,0) : 0 <= x < 1}
    slit_mask = np.ones((Nx, Ny), dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            # If y is very close to 0 and x in [0,1)
            if abs(Y[i, j]) < max(dx, dy) * 0.5 and (0 <= X[i, j] < 1):
                slit_mask[i, j] = False

    # --- Initial guess ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Apply Dirichlet BCs on outer boundary ---
    u[0, :] = eval_boundary_u(x[0], y)
    u[-1, :] = eval_boundary_u(x[-1], y)
    u[:, 0] = eval_boundary_u(x, y[0])
    u[:, -1] = eval_boundary_u(x, y[-1])

    # --- Apply Dirichlet BCs on slit (both sides) ---
    for i in range(Nx):
        for j in range(Ny):
            if not slit_mask[i, j]:
                u[i, j] = 0.0

    # --- Jacobi iteration for Laplace's equation (2nd order for robustness) ---
    # Use only 2nd order FD for stability and robustness
    max_iter = 20000
    tol_jacobi = 1e-7
    u_new = u.copy()
    dx2 = dx * dx
    dy2 = dy * dy

    for it in range(max_iter):
        u_old = u_new.copy()
        # Jacobi update for interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if not slit_mask[i, j]:
                    continue
                # Only update if all neighbors are in domain
                if not (slit_mask[i-1, j] and slit_mask[i+1, j] and slit_mask[i, j-1] and slit_mask[i, j+1]):
                    continue
                sum_x = (u_old[i-1, j] + u_old[i+1, j]) / dx2
                sum_y = (u_old[i, j-1] + u_old[i, j+1]) / dy2
                denom = 2/dx2 + 2/dy2
                u_new[i, j] = (sum_x + sum_y) / denom
        # Re-impose Dirichlet BCs on outer boundary
        u_new[0, :] = eval_boundary_u(x[0], y)
        u_new[-1, :] = eval_boundary_u(x[-1], y)
        u_new[:, 0] = eval_boundary_u(x, y[0])
        u_new[:, -1] = eval_boundary_u(x, y[-1])
        # Re-impose Dirichlet BCs on slit
        for i in range(Nx):
            for j in range(Ny):
                if not slit_mask[i, j]:
                    u_new[i, j] = 0.0
        # Check convergence (only on slit_mask points)
        diff = np.abs(u_new - u_old)
        max_diff = np.max(diff[slit_mask])
        if max_diff < tol_jacobi:
            break
    u = u_new.copy()

    # --- Residual computation (2nd order Laplacian) ---
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if not slit_mask[i, j]:
                continue
            if not (slit_mask[i-1, j] and slit_mask[i+1, j] and slit_mask[i, j-1] and slit_mask[i, j+1]):
                continue
            lap = (
                (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx2 +
                (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy2
            )
            residual[i, j] = -lap
    residual[~slit_mask] = 0.0

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady-state problem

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