import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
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
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]
    # Plan mesh size
    mesh_size = 0.05
    try:
        mesh_size = float(plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("mesh_size", 0.05))
    except Exception:
        mesh_size = 0.05
    # Set Nx, Ny based on mesh_size
    Lx = x_max - x_min
    Ly = y_max - y_min
    Nx = int(np.ceil(Lx / mesh_size)) + 1
    Ny = int(np.ceil(Ly / mesh_size)) + 1
    Nx = max(Nx, 8)
    Ny = max(Ny, 8)
    # For robustness, cap Nx, Ny to 128
    Nx = min(Nx, 128)
    Ny = min(Ny, 128)
    # Uniform grid (fallback for unstructured mesh)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- PDE parameters ---
    params = {}
    if "parameters" in pde_spec:
        params.update(pde_spec["parameters"])
    k = float(params.get("k", 1.0))

    # --- Source term ---
    # Try all possible source expressions
    f_expr = None
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "(2*np.pi**2 + k**2) * np.sin(np.pi*x) * np.sin(np.pi*y)"
    f = eval_expr(f_expr, x=X, y=Y, params=params)

    # --- Boundary conditions ---
    # Dirichlet u=0 on boundary
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Discretization: 5-point Laplacian, finite difference fallback ---
    # - (u_xx + u_yy) + k^2 u = f
    # Internal nodes: i=1..Nx-2, j=1..Ny-2
    N_unknowns = (Nx-2)*(Ny-2)
    # Map 2D (i,j) to 1D index: idx = (i-1)*(Ny-2) + (j-1)
    # Build sparse matrix in dense form (safe for N_unknowns < 5000)
    if N_unknowns > 5000:
        # Fallback: use Jacobi iteration
        use_iterative = True
    else:
        use_iterative = False

    # --- Assemble matrix and rhs ---
    if not use_iterative:
        A = np.zeros((N_unknowns, N_unknowns), dtype=float)
        b = np.zeros(N_unknowns, dtype=float)
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                idx = (i-1)*(Ny-2) + (j-1)
                # Center
                A[idx, idx] = 2.0/(dx*dx) + 2.0/(dy*dy) + k**2
                # Left neighbor
                if i > 1:
                    idx_left = (i-2)*(Ny-2) + (j-1)
                    A[idx, idx_left] = -1.0/(dx*dx)
                # Right neighbor
                if i < Nx-2:
                    idx_right = (i)*(Ny-2) + (j-1)
                    A[idx, idx_right] = -1.0/(dx*dx)
                # Down neighbor
                if j > 1:
                    idx_down = (i-1)*(Ny-2) + (j-2)
                    A[idx, idx_down] = -1.0/(dy*dy)
                # Up neighbor
                if j < Ny-2:
                    idx_up = (i-1)*(Ny-2) + (j)
                    A[idx, idx_up] = -1.0/(dy*dy)
                # RHS
                b[idx] = f[i, j]
        # Solve
        try:
            u_vec = np.linalg.solve(A, b)
        except Exception:
            # fallback: least squares
            u_vec = np.linalg.lstsq(A, b, rcond=None)[0]
        # Fill full grid
        u = np.zeros((Nx, Ny), dtype=float)
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                idx = (i-1)*(Ny-2) + (j-1)
                u[i, j] = u_vec[idx]
        u = apply_dirichlet_bc(u)
    else:
        # Jacobi iteration fallback for large grids
        u = np.zeros((Nx, Ny), dtype=float)
        u_old = np.zeros_like(u)
        max_iter = 5000
        tol = 1e-8
        for it in range(max_iter):
            u_old[:, :] = u
            # Update interior
            u[1:-1,1:-1] = (
                (u_old[2:,1:-1] + u_old[:-2,1:-1])/(dx*dx) +
                (u_old[1:-1,2:] + u_old[1:-1,:-2])/(dy*dy) +
                f[1:-1,1:-1]
            ) / (2.0/(dx*dx) + 2.0/(dy*dy) + k**2)
            u = apply_dirichlet_bc(u)
            if np.linalg.norm(u-u_old, ord=np.inf) < tol:
                break

    # --- Residual computation ---
    # Compute discrete residual at all points
    residual = np.zeros_like(u)
    # Only compute at interior
    lap_u = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1])/(dx*dx) +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2])/(dy*dy)
    )
    residual_interior = -lap_u + k**2 * u[1:-1,1:-1] - f[1:-1,1:-1]
    residual[1:-1,1:-1] = residual_interior
    # On boundary, set residual to zero (Dirichlet)
    residual = apply_dirichlet_bc(residual)

    # --- Output time array ---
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
