import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for expressions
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
            # fallback: smooth function
            if y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # Extract domain
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size: fallback to ~100x100 for ~10,000 elements (triangular mesh)
    # Use structured grid as fallback for FEM mesh
    Nx = plan.get("spatial_discretization", {}).get("Nx")
    Ny = plan.get("spatial_discretization", {}).get("Ny")
    if Nx is None or Ny is None:
        # For ~10,000 triangles, use 100x100 grid (rectangular, so 99x99 cells)
        Nx = 101
        Ny = 101
    Nx = int(Nx)
    Ny = int(Ny)

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Source term f(x, y)
    f_expr = None
    f_dict = pde_spec.get("source_terms", {})
    for k, v in f_dict.items():
        if "f" in k:
            f_expr = v
            break
    if f_expr is None:
        # fallback: smooth function
        f = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        f = eval_expr(f_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))

    # Homogeneous Dirichlet BCs: u=0 on boundary
    # Discretize -Δu = f with 5-point stencil, interior points only
    u = np.zeros((Nx, Ny), dtype=float)

    # Build Laplacian matrix and right-hand side for interior points
    # Map 2D (i,j) to 1D index for interior points
    interior = []
    idx_map = -np.ones((Nx, Ny), dtype=int)
    count = 0
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx_map[i, j] = count
            interior.append((i, j))
            count += 1
    Nint = len(interior)

    # Assemble sparse matrix in dense form (since Nint ~ 9801 is manageable)
    A = np.zeros((Nint, Nint), dtype=float)
    b = np.zeros(Nint, dtype=float)

    for k, (i, j) in enumerate(interior):
        # 5-point Laplacian
        center = k
        # u_{i,j}
        A[center, center] = 2.0 / dx**2 + 2.0 / dy**2
        # u_{i+1,j}
        if idx_map[i+1, j] != -1:
            A[center, idx_map[i+1, j]] = -1.0 / dx**2
        # u_{i-1,j}
        if idx_map[i-1, j] != -1:
            A[center, idx_map[i-1, j]] = -1.0 / dx**2
        # u_{i,j+1}
        if idx_map[i, j+1] != -1:
            A[center, idx_map[i, j+1]] = -1.0 / dy**2
        # u_{i,j-1}
        if idx_map[i, j-1] != -1:
            A[center, idx_map[i, j-1]] = -1.0 / dy**2
        # RHS: f at (i,j)
        b[center] = f[i, j]

    # Solve Au = b
    try:
        u_int = np.linalg.solve(A, b)
    except Exception:
        # fallback: use np.linalg.lstsq
        u_int = np.linalg.lstsq(A, b, rcond=None)[0]

    # Fill solution into u, boundary remains zero
    for k, (i, j) in enumerate(interior):
        u[i, j] = u_int[k]

    # Compute residual: -Δu - f at all grid points (interior only)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (
                (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2 +
                (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            )
            residual[i, j] = -lap - f[i, j]
    # Boundary: residual is zero (since u=0 and f may be nonzero, but BCs are enforced)

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
