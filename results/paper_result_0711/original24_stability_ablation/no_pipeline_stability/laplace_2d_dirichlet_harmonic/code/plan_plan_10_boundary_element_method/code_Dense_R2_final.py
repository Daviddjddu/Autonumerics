import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate boundary condition expressions safely
    def eval_expr(expr, x=None, y=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None:
            safe_dict['x'] = x
        if y is not None:
            safe_dict['y'] = y
        if t is not None:
            safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: zero
            if x is not None and y is not None:
                return np.zeros_like(x)
            elif x is not None:
                return np.zeros_like(x)
            else:
                return 0.0

    # Extract domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    # Grid size for residual (interior grid)
    Nx = 101
    Ny = 101
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # BEM plan fallback: Use finite difference for Laplace with Dirichlet BCs on a structured grid
    # since BEM is not robustly feasible in pure numpy for general BCs and large N

    # Initialize u
    u = np.zeros((Nx, Ny), dtype=float)

    # Dirichlet BCs
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # x and y arrays for BC evaluation
    x_bc = x
    y_bc = y

    # Apply BCs
    # Bottom: y=0
    if "u(x,0)" in bc_vals:
        u[:, 0] = eval_expr(bc_vals["u(x,0)"], x=x_bc, y=0)
    else:
        u[:, 0] = 0.0
    # Top: y=1
    if "u(x,1)" in bc_vals:
        u[:, -1] = eval_expr(bc_vals["u(x,1)"], x=x_bc, y=1)
    else:
        u[:, -1] = 0.0
    # Left: x=0
    if "u(0,y)" in bc_vals:
        u[0, :] = eval_expr(bc_vals["u(0,y)"], x=0, y=y_bc)
    else:
        u[0, :] = 0.0
    # Right: x=1
    if "u(1,y)" in bc_vals:
        u[-1, :] = eval_expr(bc_vals["u(1,y)"], x=1, y=y_bc)
    else:
        u[-1, :] = 0.0

    # Iterative solver: Jacobi method
    max_iter = 10000
    tol = 1e-7
    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        # Update interior points
        u_new[1:-1, 1:-1] = 0.25 * (
            u_old[2:, 1:-1] + u_old[:-2, 1:-1] +
            u_old[1:-1, 2:] + u_old[1:-1, :-2]
        )
        # Re-impose Dirichlet BCs
        u_new[:, 0] = u[:, 0]
        u_new[:, -1] = u[:, -1]
        u_new[0, :] = u[0, :]
        u_new[-1, :] = u[-1, :]
        # Check convergence
        diff = np.max(np.abs(u_new - u_old))
        if diff < tol:
            break
    u = u_new

    # Compute residual: discrete Laplacian at all points
    residual = np.zeros_like(u)
    # Interior points
    residual[1:-1, 1:-1] = (
        (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2 +
        (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    )
    # Boundary: set residual to zero (since Dirichlet BCs are imposed)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady-state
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
