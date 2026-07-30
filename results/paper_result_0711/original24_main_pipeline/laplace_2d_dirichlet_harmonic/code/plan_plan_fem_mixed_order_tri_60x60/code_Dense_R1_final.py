import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_bc_expr(expr, x=None, y=None):
        # Evaluate a boundary condition expression safely
        try:
            local_ns = {'np': np}
            if x is not None:
                local_ns['x'] = x
            if y is not None:
                local_ns['y'] = y
            return eval(expr, {"__builtins__": {}}, local_ns)
        except Exception:
            # Fallback: zero
            if x is not None:
                return np.zeros_like(x)
            if y is not None:
                return np.zeros_like(y)
            return 0.0

    # --- Extract domain and grid info ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None:
        Nx = 64
    if Ny is None:
        Ny = 64

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Parse BC expressions
    bc_x0_expr = bc_vals.get("u(0,y)", "0")
    bc_x1_expr = bc_vals.get("u(1,y)", "0")
    bc_y0_expr = bc_vals.get("u(x,0)", "0")
    bc_y1_expr = bc_vals.get("u(x,1)", "0")

    # --- Initialize solution ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Apply Dirichlet BCs ---
    # x = x_min (left)
    u[0, :] = eval_bc_expr(bc_x0_expr, y=y)
    # x = x_max (right)
    u[-1, :] = eval_bc_expr(bc_x1_expr, y=y)
    # y = y_min (bottom)
    u[:, 0] = eval_bc_expr(bc_y0_expr, x=x)
    # y = y_max (top)
    u[:, -1] = eval_bc_expr(bc_y1_expr, x=x)

    # --- Source term (Laplace: zero) ---
    f = np.zeros((Nx, Ny), dtype=float)

    # --- Iterative solver: Jacobi method ---
    max_iter = 10000
    tol = 1e-8
    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        # Jacobi update for interior points
        u_new[1:-1,1:-1] = 0.5 * (
            (u_old[2:,1:-1] + u_old[:-2,1:-1]) * dy**2 +
            (u_old[1:-1,2:] + u_old[1:-1,:-2]) * dx**2 -
            f[1:-1,1:-1] * dx**2 * dy**2
        ) / (dx**2 + dy**2)
        # Re-impose Dirichlet BCs
        u_new[0, :] = eval_bc_expr(bc_x0_expr, y=y)
        u_new[-1, :] = eval_bc_expr(bc_x1_expr, y=y)
        u_new[:, 0] = eval_bc_expr(bc_y0_expr, x=x)
        u_new[:, -1] = eval_bc_expr(bc_y1_expr, x=x)
        # Check convergence
        diff = np.max(np.abs(u_new - u_old))
        if diff < tol:
            break
    u = u_new

    # --- Residual computation ---
    residual = np.zeros_like(u)
    # Discrete Laplacian at interior points
    residual[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )
    # For Dirichlet BCs, residual at boundary is zero

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady-state

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
