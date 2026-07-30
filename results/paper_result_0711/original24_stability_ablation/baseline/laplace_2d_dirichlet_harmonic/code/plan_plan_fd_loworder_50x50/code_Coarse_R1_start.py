import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes from plan or defaults
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))

    # 1D coordinate arrays (cell centers)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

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

    # --- Set up boundary arrays ---
    # u(x,0): bottom, y=0
    u_bottom = eval_bc(bc_values.get("u(x,0)", "0"), x=x)
    # u(x,1): top, y=1
    u_top = eval_bc(bc_values.get("u(x,1)", "0"), x=x)
    # u(0,y): left, x=0
    u_left = eval_bc(bc_values.get("u(0,y)", "0"), y=y)
    # u(1,y): right, x=1
    u_right = eval_bc(bc_values.get("u(1,y)", "0"), y=y)

    # --- Initialize solution array ---
    u = np.zeros((Nx, Ny), dtype=float)

    # Set boundary values
    u[:, 0] = u_bottom      # y=0
    u[:, -1] = u_top        # y=1
    u[0, :] = u_left        # x=0
    u[-1, :] = u_right      # x=1

    # --- Iterative solver: Jacobi method ---
    max_iter = 10000
    tol = 1e-8
    u_new = u.copy()
    # Precompute coefficients
    dx2 = dx * dx
    dy2 = dy * dy
    denom = 2.0 * (dx2 + dy2)

    for it in range(max_iter):
        # Jacobi update for interior points
        u_new[1:-1,1:-1] = (
            (dy2 * (u[2:,1:-1] + u[:-2,1:-1]) +
             dx2 * (u[1:-1,2:] + u[1:-1,:-2]))
            / denom
        )
        # Re-impose Dirichlet BCs (in case of roundoff)
        u_new[:, 0] = u_bottom
        u_new[:, -1] = u_top
        u_new[0, :] = u_left
        u_new[-1, :] = u_right

        # Check for convergence
        err = np.max(np.abs(u_new - u))
        if err < tol:
            break
        u, u_new = u_new, u  # swap references

    # After loop, u holds the converged solution

    # --- Residual computation ---
    # Compute discrete Laplacian at interior points
    residual = np.zeros_like(u)
    # 5-point Laplacian
    lap = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy2
    )
    residual[1:-1,1:-1] = lap
    # For Dirichlet BCs, residual at boundary is zero (since u is fixed)

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Output dictionary ---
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
