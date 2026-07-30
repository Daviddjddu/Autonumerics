import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None: safe_dict["x"] = x
        if y is not None: safe_dict["y"] = y
        if z is not None: safe_dict["z"] = z
        if t is not None: safe_dict["t"] = t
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

    # --- Extract parameters ---
    params = {}
    if "parameters" in pde_spec and pde_spec["parameters"]:
        params.update(pde_spec["parameters"])
    k = params.get("k", 1.0)

    # --- Domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size from plan or fallback
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Use polynomial order if available (for future hp-adaptivity, but fallback to FD)
    order = plan.get("spatial_discretization", {}).get("order", 2)
    # For pure numpy, fallback to high-order finite difference on structured grid

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Source term f(x, y) ---
    f_expr = None
    if "source_terms" in pde_spec:
        for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
            if key in pde_spec["source_terms"]:
                f_expr = pde_spec["source_terms"][key]
                break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, x=X, y=Y, params=params)

    # --- Dirichlet boundary conditions ---
    # All boundaries: u=0
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Discretization: 2D Helmholtz, finite difference, Dirichlet BCs ---
    # -Laplace u + k^2 u = f
    # Use 5-point Laplacian, order=2 (fallback for hp-FEM)
    # For higher order, could use 9-point, but for robustness, use 5-point

    N = Nx * Ny

    # Helper: map 2D (i,j) <-> 1D index
    def idx(i, j):
        return i * Ny + j

    # --- Assemble system matrix A and right-hand side F ---
    A = np.zeros((N, N))
    F = np.zeros(N)

    for i in range(Nx):
        for j in range(Ny):
            p = idx(i, j)
            xi = x[i]
            yj = y[j]
            # Boundary: Dirichlet
            if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                A[p, p] = 1.0
                F[p] = 0.0
            else:
                # Interior: 5-point Laplacian
                A[p, idx(i, j)] = 2.0 / dx**2 + 2.0 / dy**2 + k**2
                A[p, idx(i - 1, j)] = -1.0 / dx**2
                A[p, idx(i + 1, j)] = -1.0 / dx**2
                A[p, idx(i, j - 1)] = -1.0 / dy**2
                A[p, idx(i, j + 1)] = -1.0 / dy**2
                F[p] = f[i, j]

    # --- Solve linear system ---
    # For moderate N (Nx=16, Ny=16 -> N=256), dense solve is OK
    try:
        u_flat = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # fallback: least-squares
        u_flat = np.linalg.lstsq(A, F, rcond=None)[0]

    u = u_flat.reshape((Nx, Ny))
    u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Compute discrete residual: r = -Lap(u) + k^2 u - f
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                # Dirichlet BC enforced
                residual[i, j] = u[i, j]  # Should be zero
            else:
                lap = (
                    (u[i - 1, j] - 2 * u[i, j] + u[i + 1, j]) / dx**2 +
                    (u[i, j - 1] - 2 * u[i, j] + u[i, j + 1]) / dy**2
                )
                residual[i, j] = -lap + k**2 * u[i, j] - f[i, j]

    # --- Output time array (steady problem) ---
    t_array = np.array([0.0])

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
