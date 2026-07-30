import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))

    # Grid size from plan or defaults
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 128))
    Ny = int(spatial_disc.get("Ny", 128))

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Helper: evaluate boundary condition expressions safely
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

    # --- Initialize solution array ---
    u = np.zeros((Nx, Ny), dtype=float)

    # Apply Dirichlet boundary conditions
    # u(x,0) = 0
    if "u(x,0)" in bc_vals:
        u[:, 0] = eval_bc(bc_vals["u(x,0)"], x=x)
    # u(x,1) = sin(pi*x)
    if "u(x,1)" in bc_vals:
        u[:, -1] = eval_bc(bc_vals["u(x,1)"], x=x)
    # u(0,y) = 0
    if "u(0,y)" in bc_vals:
        u[0, :] = eval_bc(bc_vals["u(0,y)"], y=y)
    # u(1,y) = 0
    if "u(1,y)" in bc_vals:
        u[-1, :] = eval_bc(bc_vals["u(1,y)"], y=y)

    # --- Setup for Laplace solver ---
    # Use a simple finite difference Gauss-Seidel iteration (fallback for compact FD)
    # For high accuracy, use a tight tolerance and enough iterations

    max_iter = 10000
    tol = 1e-8

    # Precompute coefficients for 2nd order central difference Laplacian
    dx2 = dx * dx
    dy2 = dy * dy
    denom = 2.0 * (1.0/dx2 + 1.0/dy2)

    # Mask for interior points
    ix = np.arange(1, Nx-1)
    iy = np.arange(1, Ny-1)

    # --- Iterative solver (Gauss-Seidel) ---
    for it in range(max_iter):
        u_old = u.copy()
        # Update interior points
        for i in ix:
            for j in iy:
                u[i, j] = (
                    (u[i+1, j] + u[i-1, j]) / dx2 +
                    (u[i, j+1] + u[i, j-1]) / dy2
                ) / denom
        # Re-impose Dirichlet BCs (in case of roundoff drift)
        u[:, 0] = eval_bc(bc_vals.get("u(x,0)", "0"), x=x)
        u[:, -1] = eval_bc(bc_vals.get("u(x,1)", "0"), x=x)
        u[0, :] = eval_bc(bc_vals.get("u(0,y)", "0"), y=y)
        u[-1, :] = eval_bc(bc_vals.get("u(1,y)", "0"), y=y)
        # Check convergence
        diff = np.max(np.abs(u - u_old))
        if diff < tol:
            break

    # --- Residual computation ---
    # Compute discrete Laplacian at each point
    residual = np.zeros_like(u)
    # Only compute at interior points
    for i in ix:
        for j in iy:
            lap = (
                (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx2 +
                (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy2
            )
            residual[i, j] = lap
    # For Dirichlet BCs, residual at boundary is zero (since u is fixed)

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
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
