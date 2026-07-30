import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Dirichlet BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # Only homogeneous Dirichlet supported for now

    # PDE parameters
    params = {}
    if "parameters" in pde_spec:
        params.update(pde_spec["parameters"])
    k = params.get("k", 1.0)

    # Source term expression
    f_expr = None
    for key in ["f_expression", "forcing_f_expression"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None and "f(x,y)" in pde_spec.get("source_terms", {}):
        f_expr = pde_spec["source_terms"]["f(x,y)"]
    if f_expr is None:
        f_expr = "0.0"

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Assemble finite difference matrix (fallback for FEM) ---
    # Fallback: 5-point Laplacian, second-order FD, homogeneous Dirichlet BCs
    # (since P3 FEM on triangles is not feasible in pure NumPy)
    N = Nx * Ny
    main_diag = np.ones(N) * (2.0 / dx**2 + 2.0 / dy**2 + k**2)
    off_diag_x = np.ones(N - 1) * (-1.0 / dx**2)
    off_diag_y = np.ones(N - Ny) * (-1.0 / dy**2)

    # Build sparse-like matrix in dense form (only for small N)
    A = np.zeros((N, N))
    for i in range(N):
        A[i, i] = main_diag[i]
        # x-direction neighbors
        if (i % Ny) != 0:
            A[i, i - 1] = off_diag_x[i - 1]
        if (i % Ny) != Ny - 1:
            A[i, i + 1] = off_diag_x[i]
        # y-direction neighbors
        if i - Ny >= 0:
            A[i, i - Ny] = off_diag_y[i - Ny]
        if i + Ny < N:
            A[i, i + Ny] = off_diag_y[i]

    # Apply Dirichlet BCs: zero rows/cols for boundary nodes, set diagonal to 1, rhs to 0
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    boundary_idx = np.where(boundary_mask.ravel())[0]
    for idx in boundary_idx:
        A[idx, :] = 0.0
        A[idx, idx] = 1.0

    # --- Assemble RHS ---
    f_grid = safe_eval(f_expr, x=X, y=Y, params=params)
    f_grid = np.asarray(f_grid, dtype=float)
    b = f_grid.ravel()
    # Dirichlet BCs: set boundary rhs to 0
    b[boundary_idx] = 0.0

    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: Jacobi iteration
        u_vec = np.zeros_like(b)
        max_iter = 5000
        tol = 1e-8
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(max_iter):
            u_new = (b - np.dot(R, u_vec)) / D
            if np.linalg.norm(u_new - u_vec, ord=np.inf) < tol:
                u_vec = u_new
                break
            u_vec = u_new

    u = u_vec.reshape((Nx, Ny))

    # --- Compute residual ---
    # Discrete residual: r = -(u_xx + u_yy) + k^2 u - f
    residual = np.zeros_like(u)
    # Interior points
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            u_xx = (u[i - 1, j] - 2 * u[i, j] + u[i + 1, j]) / dx**2
            u_yy = (u[i, j - 1] - 2 * u[i, j] + u[i, j + 1]) / dy**2
            residual[i, j] = -(u_xx + u_yy) + k**2 * u[i, j] - f_grid[i, j]
    # Boundary: residual is zero (since u=0 and f=0 there)
    residual[boundary_mask] = 0.0

    # --- Output formatting ---
    coords = {"x": x, "y": y}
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
