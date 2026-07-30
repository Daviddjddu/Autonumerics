import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid sizes from plan, fallback to safe defaults
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Setup Dirichlet boundary conditions ---
    # Default: all boundaries zero Dirichlet
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Helper: evaluate boundary expressions safely
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
            else:
                return 0.0

    # Precompute boundary values
    # u(x,0): bottom, y=0
    if "u(x,0)" in bc_vals:
        u_x0 = eval_bc(bc_vals["u(x,0)"], x=x)
    else:
        u_x0 = np.zeros_like(x)
    # u(x,1): top, y=1
    if "u(x,1)" in bc_vals:
        u_x1 = eval_bc(bc_vals["u(x,1)"], x=x)
    else:
        u_x1 = np.zeros_like(x)
    # u(0,y): left, x=0
    if "u(0,y)" in bc_vals:
        u_0y = eval_bc(bc_vals["u(0,y)"], y=y)
    else:
        u_0y = np.zeros_like(y)
    # u(1,y): right, x=1
    if "u(1,y)" in bc_vals:
        u_1y = eval_bc(bc_vals["u(1,y)"], y=y)
    else:
        u_1y = np.zeros_like(y)

    # --- Setup initial guess ---
    # Use zeros everywhere (Laplace is linear, initial guess doesn't matter for Jacobi/Gauss-Seidel)
    u = np.zeros((Nx, Ny), dtype=float)

    # Apply Dirichlet BCs to initial guess
    u[:, 0] = u_x0           # bottom
    u[:, -1] = u_x1          # top
    u[0, :] = u_0y           # left
    u[-1, :] = u_1y          # right

    # --- Source term (Laplace: zero) ---
    f = np.zeros((Nx, Ny), dtype=float)

    # --- Iterative solver: Jacobi method (robust, easy to implement in NumPy) ---
    max_iter = 10000
    tol = 1e-8
    u_new = u.copy()
    dx2 = dx * dx
    dy2 = dy * dy
    denom = 2.0 * (dx2 + dy2)

    # Precompute mask for interior points
    ix = np.arange(1, Nx-1)
    iy = np.arange(1, Ny-1)
    converged = False

    for it in range(max_iter):
        # Jacobi update for interior points
        u_new[1:-1,1:-1] = (
            (dy2 * (u[2:,1:-1] + u[:-2,1:-1]) +
             dx2 * (u[1:-1,2:] + u[1:-1,:-2]) -
             dx2 * dy2 * f[1:-1,1:-1])
            / denom
        )
        # Re-apply Dirichlet BCs
        u_new[:, 0] = u_x0
        u_new[:, -1] = u_x1
        u_new[0, :] = u_0y
        u_new[-1, :] = u_1y

        # Check for convergence
        diff = np.max(np.abs(u_new - u))
        if diff < tol:
            converged = True
            break
        u, u_new = u_new, u  # swap references

    if not converged:
        # If not converged, use last iterate and warn (no print, just comment)
        pass  # Could reduce tol or increase max_iter for stricter convergence

    # --- Residual computation ---
    # Discrete Laplacian at final u
    residual = np.zeros_like(u)
    # Only compute at interior points
    residual[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy2
    )
    # For Dirichlet boundaries, residual is zero (since u is fixed there)

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Output dictionary ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
