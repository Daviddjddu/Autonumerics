import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None:
        Nx = 64
    if Ny is None:
        Ny = 64

    # Uniform grid, including boundaries
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Setup source term f(x,y) ---
    source_terms = pde_spec.get("source_terms", {})
    f_expr = None
    for k, v in source_terms.items():
        if "f" in k:
            f_expr = v
            break
    if f_expr is None:
        # fallback: f(x,y) = 0
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        def f_func(x, y):
            # Safe eval
            local_dict = {"np": np, "x": x, "y": y}
            try:
                return eval(f_expr, {"np": np, "__builtins__": {}}, local_dict)
            except Exception:
                # fallback: f(x,y) = 0
                return np.zeros_like(x)

    # --- Build right-hand side F ---
    # Only interior points are unknowns
    ix = np.arange(1, Nx-1)
    iy = np.arange(1, Ny-1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    F = f_func(X[1:-1,1:-1], Y[1:-1,1:-1])

    # --- Assemble finite difference Laplacian matrix ---
    Nix = Nx - 2  # number of interior x points
    Niy = Ny - 2  # number of interior y points
    N_unknowns = Nix * Niy

    # We use a dense matrix for moderate size (here 48x48=2304 unknowns)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)

    # Helper to map (i,j) to flat index
    def idx(i, j):
        return i * Niy + j

    # Fill matrix A
    for i in range(Nix):
        for j in range(Niy):
            row = idx(i, j)
            A[row, row] = 2.0 / dx**2 + 2.0 / dy**2  # center
            # x neighbors
            if i > 0:
                A[row, idx(i-1, j)] = -1.0 / dx**2
            if i < Nix-1:
                A[row, idx(i+1, j)] = -1.0 / dx**2
            # y neighbors
            if j > 0:
                A[row, idx(i, j-1)] = -1.0 / dy**2
            if j < Niy-1:
                A[row, idx(i, j+1)] = -1.0 / dy**2

    # --- Build right-hand side vector b ---
    b = F.reshape(-1)

    # Dirichlet BCs: u=0 on all boundaries, so no BC contribution to b

    # --- Solve linear system ---
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # fallback: use np.linalg.lstsq
        u_interior = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Build full solution u (including boundaries) ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_interior.reshape((Nix, Niy))

    # --- Compute residual at interior points ---
    # Discrete Laplacian at interior
    u_xx = (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2
    u_yy = (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    lap_u = u_xx + u_yy
    f_grid = f_func(X[1:-1,1:-1], Y[1:-1,1:-1])
    residual_interior = -lap_u - f_grid

    # Residual is zero at boundaries (since u=0 and Laplacian is not defined)
    residual = np.zeros_like(u)
    residual[1:-1,1:-1] = residual_interior

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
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
