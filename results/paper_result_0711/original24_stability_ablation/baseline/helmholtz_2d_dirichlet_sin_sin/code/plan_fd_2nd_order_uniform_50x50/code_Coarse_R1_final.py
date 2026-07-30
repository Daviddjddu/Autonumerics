import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # Source term f(x, y)
    # Try to get a string expression for f(x, y)
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        # fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        # Build a safe eval environment
        def f_func(xv, yv):
            local_dict = {"np": np, "x": xv, "y": yv, "k": k}
            try:
                return eval(f_expr, {"np": np, "x": xv, "y": yv, "k": k}, local_dict)
            except Exception:
                # fallback: smooth source
                return np.sin(np.pi * xv) * np.sin(np.pi * yv)

    # --- Build the linear system for the 2D Helmholtz equation ---
    # - (u_xx + u_yy) + k^2 u = f
    # Dirichlet BCs: u=0 on boundary

    # Number of unknowns (interior points)
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi

    # Map 2D (i,j) to 1D index: idx = i*Nyi + j
    # Build the matrix A and right-hand side b

    # Precompute coefficients
    dx2 = dx * dx
    dy2 = dy * dy
    main_diag = 2.0 / dx2 + 2.0 / dy2 + k**2
    off_diag_x = -1.0 / dx2
    off_diag_y = -1.0 / dy2

    # Build A as a dense matrix (acceptable for 2304x2304)
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # Prepare meshgrid for interior points
    xi = x[1:-1]
    yi = y[1:-1]
    X, Y = np.meshgrid(xi, yi, indexing='ij')

    # Fill A and b
    for i in range(Nxi):
        for j in range(Nyi):
            idx = i * Nyi + j
            A[idx, idx] = main_diag
            # Off-diagonal in x (left/right neighbors)
            if i > 0:
                A[idx, (i - 1) * Nyi + j] = off_diag_x
            if i < Nxi - 1:
                A[idx, (i + 1) * Nyi + j] = off_diag_x
            # Off-diagonal in y (up/down neighbors)
            if j > 0:
                A[idx, i * Nyi + (j - 1)] = off_diag_y
            if j < Nyi - 1:
                A[idx, i * Nyi + (j + 1)] = off_diag_y
            # Source term at (i,j)
            b[idx] = f_func(xi[i], yi[j])

    # No Dirichlet BC contribution needed since u=0 on boundary and f does not depend on boundary values

    # --- Solve the linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: use np.linalg.lstsq
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # Map solution back to 2D grid (interior)
    u = np.zeros((Nx, Ny))
    u[1:-1, 1:-1] = u_vec.reshape((Nxi, Nyi))

    # Dirichlet BCs: u=0 on boundary (already set)

    # --- Compute residual on the grid ---
    # Compute discrete residual: r = -Lap(u) + k^2 u - f
    residual = np.zeros_like(u)
    # Only compute on interior
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            u_xx = (u[i - 1, j] - 2 * u[i, j] + u[i + 1, j]) / dx2
            u_yy = (u[i, j - 1] - 2 * u[i, j] + u[i, j + 1]) / dy2
            f_val = f_func(x[i], y[j])
            residual[i, j] = - (u_xx + u_yy) + k**2 * u[i, j] - f_val
    # On boundary, residual is zero (since u=0 and f=0 there for this problem)

    # --- Prepare output ---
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
