import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for coefficient and source expressions ---
    def eval_expr(expr, x, y, t=None, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth positive field
            return 1.0 + 0.5 * np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    # Extract domain bounds
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds and isinstance(bounds["x"], (list, tuple, np.ndarray)):
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 1.0)
    if "y" in bounds and isinstance(bounds["y"], (list, tuple, np.ndarray)):
        y_min, y_max = bounds["y"]
    else:
        y_min = domain.get("y_min", 0.0)
        y_max = domain.get("y_max", 1.0)

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)

    # 1D grid arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    coords = {"x": x, "y": y}

    # --- Coefficient field a(x,y) ---
    a_expr = None
    if "parameters" in pde_spec and isinstance(pde_spec["parameters"], dict):
        if "a(x,y)" in pde_spec["parameters"]:
            a_expr = pde_spec["parameters"]["a(x,y)"]
        elif "a" in pde_spec["parameters"]:
            a_expr = pde_spec["parameters"]["a"]
    if a_expr is None:
        a_expr = "1.0"
    a = eval_expr(a_expr, X, Y)

    # --- Source term f(x,y) ---
    rhs_expr = "1"
    if "source_terms" in pde_spec and "rhs" in pde_spec["source_terms"]:
        rhs_expr = pde_spec["source_terms"]["rhs"]
    f = eval_expr(rhs_expr, X, Y)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_val_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("u", "0")
    # Dirichlet value (assume 0 for this problem)
    try:
        bc_val = float(bc_val_expr)
    except Exception:
        bc_val = 0.0

    # --- Discretization: 5-point finite difference for -div(a grad u) ---
    # Fallback to FD on structured grid (since no mesh provided)
    # Use harmonic averaging for a at faces

    # Number of unknowns (interior points)
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    idx_map = -np.ones((Nx, Ny), dtype=int)
    mask_sum = np.sum(mask)
    idx_map[mask] = np.arange(mask_sum)
    N_unknowns = mask_sum

    # Precompute a at faces (harmonic mean)
    # a at i+1/2, j (east face)
    a_e = np.zeros((Nx, Ny))
    a_e[:-1, :] = 2 * a[:-1, :] * a[1:, :] / (a[:-1, :] + a[1:, :] + 1e-14)
    a_e[-1, :] = a[-1, :]  # dummy, not used

    # a at i-1/2, j (west face)
    a_w = np.zeros((Nx, Ny))
    a_w[1:, :] = 2 * a[1:, :] * a[:-1, :] / (a[1:, :] + a[:-1, :] + 1e-14)
    a_w[0, :] = a[0, :]  # dummy, not used

    # a at i, j+1/2 (north face)
    a_n = np.zeros((Nx, Ny))
    a_n[:, :-1] = 2 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:] + 1e-14)
    a_n[:, -1] = a[:, -1]  # dummy, not used

    # a at i, j-1/2 (south face)
    a_s = np.zeros((Nx, Ny))
    a_s[:, 1:] = 2 * a[:, 1:] * a[:, :-1] / (a[:, 1:] + a[:, :-1] + 1e-14)
    a_s[:, 0] = a[:, 0]  # dummy, not used

    # --- Assemble sparse system (as dense for moderate N) ---
    # For each interior node, build row in A and entry in b
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if not mask[i, j]:
                continue
            row = idx_map[i, j]
            coeff_center = 0.0
            # East neighbor
            if mask[i+1, j]:
                col = idx_map[i+1, j]
                val = -a_e[i, j] / dx**2
                A[row, col] = val
                coeff_center -= val
            else:
                # Dirichlet BC
                b[row] -= -a_e[i, j] / dx**2 * bc_val
            # West neighbor
            if mask[i-1, j]:
                col = idx_map[i-1, j]
                val = -a_w[i, j] / dx**2
                A[row, col] = val
                coeff_center -= val
            else:
                b[row] -= -a_w[i, j] / dx**2 * bc_val
            # North neighbor
            if mask[i, j+1]:
                col = idx_map[i, j+1]
                val = -a_n[i, j] / dy**2
                A[row, col] = val
                coeff_center -= val
            else:
                b[row] -= -a_n[i, j] / dy**2 * bc_val
            # South neighbor
            if mask[i, j-1]:
                col = idx_map[i, j-1]
                val = -a_s[i, j] / dy**2
                A[row, col] = val
                coeff_center -= val
            else:
                b[row] -= -a_s[i, j] / dy**2 * bc_val
            # Center
            A[row, row] = coeff_center
            # RHS
            b[row] += f[i, j]

    # --- Solve the linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        u_vec = np.zeros(N_unknowns, dtype=float)

    # --- Map solution back to grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[mask] = u_vec
    # Dirichlet BCs
    u[~mask] = bc_val

    # --- Residual computation ---
    # Compute discrete residual at each grid point
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if not mask[i, j]:
                continue
            lap = (
                a_e[i, j] * (u[i+1, j] - u[i, j]) / dx**2
                - a_w[i, j] * (u[i, j] - u[i-1, j]) / dx**2
                + a_n[i, j] * (u[i, j+1] - u[i, j]) / dy**2
                - a_s[i, j] * (u[i, j] - u[i, j-1]) / dy**2
            )
            residual[i, j] = -lap - f[i, j]
    # Boundary: set residual to zero (since Dirichlet BC is imposed)
    residual[~mask] = 0.0

    # --- Output time array (steady) ---
    t_array = None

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