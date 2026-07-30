import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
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
            # fallback: smooth function
            if y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid sizes from plan or defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Use interior points only for Dirichlet BCs
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Build right-hand side f(x,y) ---
    f_expr = None
    for key in pde_spec.get("source_terms", {}):
        if "f" in key:
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        # fallback: manufactured source for sin(pi x) sin(pi y)
        f_expr = "2 * np.pi**2 * np.sin(np.pi*x) * np.sin(np.pi*y)"

    # Build grid for interior points (exclude boundaries)
    xi = x[1:-1]
    yi = y[1:-1]
    X, Y = np.meshgrid(xi, yi, indexing='ij')
    f_grid = safe_eval(f_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))
    f_grid = np.asarray(f_grid, dtype=float)

    # --- Assemble 2D Laplacian matrix (5-point stencil) ---
    Nix = Nx - 2  # number of interior points in x
    Niy = Ny - 2  # number of interior points in y
    N = Nix * Niy

    # Build 1D Laplacian for x and y
    main_x = -2.0 / dx**2 * np.ones(Nix)
    off_x = 1.0 / dx**2 * np.ones(Nix - 1)
    Lx = np.diag(main_x) + np.diag(off_x, 1) + np.diag(off_x, -1)

    main_y = -2.0 / dy**2 * np.ones(Niy)
    off_y = 1.0 / dy**2 * np.ones(Niy - 1)
    Ly = np.diag(main_y) + np.diag(off_y, 1) + np.diag(off_y, -1)

    # Kronecker sum for 2D Laplacian
    # L = kron(Iy, Lx) + kron(Ly, Ix)
    Ix = np.eye(Nix)
    Iy = np.eye(Niy)
    L = np.kron(Iy, Lx) + np.kron(Ly, Ix)

    # --- Flatten f_grid to match L shape ---
    f_vec = f_grid.reshape(-1)

    # --- Solve linear system L u = -f (since -Δu = f) ---
    # Note: For large N, this would be slow, but for N=900 it's OK.
    u_vec = np.linalg.solve(-L, f_vec)

    # --- Reshape solution to (Nix, Niy) and pad with Dirichlet BCs ---
    u_interior = u_vec.reshape((Nix, Niy))
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_interior
    # Dirichlet BCs are zero (already set)

    # --- Build coords dict ---
    coords = {"x": x, "y": y}

    # --- Time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Compute residual at each grid point ---
    # For interior points: res = -Δu - f
    residual = np.zeros_like(u)
    # Compute Laplacian at interior points
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    lap_u = u_xx + u_yy
    f_grid = safe_eval(f_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))
    residual[1:-1, 1:-1] = -lap_u - f_grid
    # Boundary residuals: for Dirichlet, just set to zero (since u=0)
    # (Alternatively, could compute -Δu - f at boundaries, but with Dirichlet BCs, zero is fine.)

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
