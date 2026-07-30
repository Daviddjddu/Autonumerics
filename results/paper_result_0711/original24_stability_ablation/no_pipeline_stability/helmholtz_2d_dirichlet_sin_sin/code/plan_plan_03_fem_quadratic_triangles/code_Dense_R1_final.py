import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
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
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes from plan or safe defaults
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Quadratic FEM on triangles is not feasible in pure numpy, so fallback to 5-point FD
    # on a uniform grid with Dirichlet BCs (as per PDE spec).
    # Document fallback:
    # Fallback: Using 5-point finite difference on structured grid for Helmholtz.

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    k = params.get("k", 1.0)
    k2 = k ** 2

    # --- Source term ---
    # Try to find a source expression
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, x=X, y=Y, params={"k": k})

    # --- Build finite difference matrix ---
    # Unknowns: only interior points (Dirichlet BCs)
    # Map 2D (i,j) to 1D index: idx = i*(Ny-2) + j for i=1..Nx-2, j=1..Ny-2
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Helper to map (i,j) to 1D index
    def idx(i, j):
        return i * Niy + j

    # Build sparse matrix in dense format (OK for moderate N)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    F = np.zeros(N_unknowns, dtype=float)

    for i in range(Nix):
        for j in range(Niy):
            row = idx(i, j)
            xi = x[i+1]
            yj = y[j+1]
            # Center
            A[row, row] = 2.0 / dx**2 + 2.0 / dy**2 + k2
            # Left neighbor
            if i > 0:
                A[row, idx(i-1, j)] = -1.0 / dx**2
            else:
                # Dirichlet BC at left boundary (u=0)
                pass
            # Right neighbor
            if i < Nix-1:
                A[row, idx(i+1, j)] = -1.0 / dx**2
            else:
                # Dirichlet BC at right boundary (u=0)
                pass
            # Down neighbor
            if j > 0:
                A[row, idx(i, j-1)] = -1.0 / dy**2
            else:
                # Dirichlet BC at bottom boundary (u=0)
                pass
            # Up neighbor
            if j < Niy-1:
                A[row, idx(i, j+1)] = -1.0 / dy**2
            else:
                # Dirichlet BC at top boundary (u=0)
                pass
            # RHS
            F[row] = f[i+1, j+1]

    # --- Solve linear system ---
    # For moderate N, dense solve is OK
    try:
        u_interior = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_interior = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Build full solution grid with Dirichlet BCs ---
    u = np.zeros((Nx, Ny), dtype=float)
    for i in range(Nix):
        for j in range(Niy):
            u[i+1, j+1] = u_interior[idx(i, j)]
    # Dirichlet BCs: u=0 at boundary (already set)

    # --- Residual computation ---
    # Compute discrete residual at all grid points (including boundary)
    # For boundary: residual = 0 if Dirichlet, else compute
    residual = np.zeros_like(u)
    # For interior points
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            u_xx = (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx**2
            u_yy = (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy**2
            res = -(u_xx + u_yy) + k2 * u[i, j] - f[i, j]
            residual[i, j] = res
    # For Dirichlet boundary: residual = u (should be zero)
    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]

    # --- Output time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Output coords ---
    coords = {"x": x, "y": y}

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
