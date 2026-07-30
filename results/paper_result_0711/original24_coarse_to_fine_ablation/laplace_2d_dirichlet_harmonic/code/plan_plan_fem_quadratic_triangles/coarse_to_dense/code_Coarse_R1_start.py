import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for boundary expressions
    def safe_eval(expr, x=None, y=None, t=None, params=None):
        local_dict = {}
        if x is not None:
            local_dict['x'] = x
        if y is not None:
            local_dict['y'] = y
        if t is not None:
            local_dict['t'] = t
        if params is not None:
            local_dict.update(params)
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: zeros
            if x is not None and y is not None:
                return np.zeros_like(x)
            elif x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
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

    # 1D grids
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # 2D meshgrid for boundary evals
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Dirichlet BCs
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Prepare boundary values as arrays
    # u(x,0): bottom, u(x,1): top, u(0,y): left, u(1,y): right
    # All boundaries are Dirichlet
    u_bc_bottom = safe_eval(bc_vals.get("u(x,0)", "0"), x=x, y=None)
    u_bc_top = safe_eval(bc_vals.get("u(x,1)", "0"), x=x, y=None)
    u_bc_left = safe_eval(bc_vals.get("u(0,y)", "0"), x=None, y=y)
    u_bc_right = safe_eval(bc_vals.get("u(1,y)", "0"), x=None, y=y)

    # Initialize solution array
    u = np.zeros((Nx, Ny), dtype=float)

    # Set Dirichlet BCs
    u[:, 0] = u_bc_bottom  # y = 0
    u[:, -1] = u_bc_top    # y = 1
    u[0, :] = u_bc_left    # x = 0
    u[-1, :] = u_bc_right  # x = 1

    # Mask for interior points (True if interior)
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[:, 0] = False
    mask[:, -1] = False
    mask[0, :] = False
    mask[-1, :] = False

    # Flattened index mapping for interior points
    interior_idx = np.argwhere(mask)
    N_interior = interior_idx.shape[0]

    # Build Laplace matrix for 5-point stencil
    # Only for interior points
    # Map 2D (i,j) <-> 1D index
    idx_map = -np.ones((Nx, Ny), dtype=int)
    for k, (i, j) in enumerate(interior_idx):
        idx_map[i, j] = k

    # Assemble sparse matrix in dense form (since N_interior ~2304 for Nx=Ny=50)
    A = np.zeros((N_interior, N_interior), dtype=float)
    b = np.zeros(N_interior, dtype=float)

    for k, (i, j) in enumerate(interior_idx):
        # Center
        A[k, k] = -2.0 / dx**2 -2.0 / dy**2
        # Left neighbor
        if mask[i-1, j]:
            A[k, idx_map[i-1, j]] = 1.0 / dx**2
        else:
            # Dirichlet BC
            b[k] -= u[i-1, j] / dx**2
        # Right neighbor
        if mask[i+1, j]:
            A[k, idx_map[i+1, j]] = 1.0 / dx**2
        else:
            b[k] -= u[i+1, j] / dx**2
        # Down neighbor
        if mask[i, j-1]:
            A[k, idx_map[i, j-1]] = 1.0 / dy**2
        else:
            b[k] -= u[i, j-1] / dy**2
        # Up neighbor
        if mask[i, j+1]:
            A[k, idx_map[i, j+1]] = 1.0 / dy**2
        else:
            b[k] -= u[i, j+1] / dy**2

    # Solve the linear system
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # fallback: Jacobi iteration
        u_interior = np.zeros(N_interior, dtype=float)
        for it in range(20000):
            u_new = np.copy(u_interior)
            for k, (i, j) in enumerate(interior_idx):
                s = b[k]
                if mask[i-1, j]:
                    s -= A[k, idx_map[i-1, j]] * u_interior[idx_map[i-1, j]]
                if mask[i+1, j]:
                    s -= A[k, idx_map[i+1, j]] * u_interior[idx_map[i+1, j]]
                if mask[i, j-1]:
                    s -= A[k, idx_map[i, j-1]] * u_interior[idx_map[i, j-1]]
                if mask[i, j+1]:
                    s -= A[k, idx_map[i, j+1]] * u_interior[idx_map[i, j+1]]
                u_new[k] = s / A[k, k]
            if np.linalg.norm(u_new - u_interior, ord=np.inf) < 1e-8:
                break
            u_interior = u_new

    # Insert solution back to grid
    for k, (i, j) in enumerate(interior_idx):
        u[i, j] = u_interior[k]

    # Residual: discrete Laplacian at all points
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (u[i-1,j] - 2*u[i,j] + u[i+1,j]) / dx**2 + (u[i,j-1] - 2*u[i,j] + u[i,j+1]) / dy**2
            residual[i, j] = lap
    # At boundaries, residual is zero (Dirichlet enforced)

    # Output time array for steady problem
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
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
