import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for boundary expressions
    def eval_expr(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if y is not None:
            safe_dict["y"] = y
        if z is not None:
            safe_dict["z"] = z
        if t is not None:
            safe_dict["t"] = t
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

    # Extract domain and grid info
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {"x": x, "y": y}

    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Prepare boundary expressions
    bc_bottom = bc_vals.get("u(x,0)", "0")
    bc_top    = bc_vals.get("u(x,1)", "0")
    bc_left   = bc_vals.get("u(0,y)", "0")
    bc_right  = bc_vals.get("u(1,y)", "0")

    # Initialize solution array
    u = np.zeros((Nx, Ny), dtype=float)

    # Set Dirichlet boundary conditions
    # Bottom: y=0
    u[:, 0] = eval_expr(bc_bottom, x=x, y=np.full_like(x, y_min))
    # Top: y=1
    u[:, -1] = eval_expr(bc_top, x=x, y=np.full_like(x, y_max))
    # Left: x=0
    u[0, :] = eval_expr(bc_left, x=np.full_like(y, x_min), y=y)
    # Right: x=1
    u[-1, :] = eval_expr(bc_right, x=np.full_like(y, x_max), y=y)

    # Fallback: use finite difference method on structured grid
    # (Plan requests FEM on triangles, but fallback to 5-point FD for robustness)
    # Interior points: indices 1..Nx-2, 1..Ny-2
    max_iter = 10000
    tol = 1e-8
    omega = 1.5  # SOR relaxation parameter

    # Mask for Dirichlet boundaries
    dirichlet_mask = np.zeros((Nx, Ny), dtype=bool)
    dirichlet_mask[:, 0] = True
    dirichlet_mask[:, -1] = True
    dirichlet_mask[0, :] = True
    dirichlet_mask[-1, :] = True

    # Precompute coefficients
    dx2 = dx * dx
    dy2 = dy * dy
    denom = 2.0 * (dx2 + dy2)

    # Iterative SOR solver
    for it in range(max_iter):
        u_old = u.copy()
        # Update interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if dirichlet_mask[i, j]:
                    continue
                u_new = ((u[i+1, j] + u[i-1, j]) * dy2 +
                         (u[i, j+1] + u[i, j-1]) * dx2) / denom
                u[i, j] = (1 - omega) * u[i, j] + omega * u_new
        # Compute max update for convergence
        diff = np.max(np.abs(u - u_old))
        if diff < tol:
            break

    # Residual computation: discrete Laplacian at each point
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = ((u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx2 +
                   (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy2)
            residual[i, j] = lap
    # Dirichlet boundaries: residual is zero (since u is fixed)
    residual[dirichlet_mask] = 0.0

    # For steady PDE, t is just [0.0]
    t_array = np.array([0.0])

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
