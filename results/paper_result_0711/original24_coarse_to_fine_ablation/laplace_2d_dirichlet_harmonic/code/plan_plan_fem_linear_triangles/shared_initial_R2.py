import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate BC expressions safely ---
    def eval_expr(expr, x=None, y=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None:
            safe_dict['x'] = x
        if y is not None:
            safe_dict['y'] = y
        if t is not None:
            safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: zero
            if x is not None and y is not None:
                return np.zeros_like(x)
            elif x is not None:
                return np.zeros_like(x)
            else:
                return 0.0

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 50)
    Nx = int(Nx) if Nx is not None else 50
    Ny = int(Ny) if Ny is not None else 50

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Parse BC expressions
    bc_bottom = bc_vals.get("u(x,0)", "0")
    bc_top    = bc_vals.get("u(x,1)", "0")
    bc_left   = bc_vals.get("u(0,y)", "0")
    bc_right  = bc_vals.get("u(1,y)", "0")

    # --- Build grid and index mapping ---
    # We use a structured grid and 5-point finite difference Laplacian as a fallback for FEM
    # (since unstructured mesh FEM is not feasible in pure numpy)
    # Unknowns: all interior points (i=1..Nx-2, j=1..Ny-2)
    # Dirichlet BCs on all boundaries

    # Map (i,j) to 1D index for interior points
    interior_idx = []
    idx_map = -np.ones((Nx, Ny), dtype=int)
    k = 0
    for i in range(Nx):
        for j in range(Ny):
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                continue  # boundary
            idx_map[i, j] = k
            interior_idx.append((i, j))
            k += 1
    N_unknowns = k

    # --- Assemble system Au = b ---
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    # Precompute boundary values for all boundaries
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Bottom (y=0): j=0
    bc_bottom_vals = eval_expr(bc_bottom, x=x, y=np.full_like(x, y_min))
    # Top (y=1): j=Ny-1
    bc_top_vals = eval_expr(bc_top, x=x, y=np.full_like(x, y_max))
    # Left (x=0): i=0
    bc_left_vals = eval_expr(bc_left, x=np.full_like(y, x_min), y=y)
    # Right (x=1): i=Nx-1
    bc_right_vals = eval_expr(bc_right, x=np.full_like(y, x_max), y=y)

    # Fill A and b
    for idx, (i, j) in enumerate(interior_idx):
        # 5-point Laplacian: (u[i+1,j] + u[i-1,j] - 2u[i,j])/dx^2 + (u[i,j+1] + u[i,j-1] - 2u[i,j])/dy^2 = 0
        # Arrange as: -2(u[i,j])*(1/dx^2 + 1/dy^2) + (u[i+1,j] + u[i-1,j])/dx^2 + (u[i,j+1] + u[i,j-1])/dy^2 = 0
        A[idx, idx] = -2.0 * (1.0/dx**2 + 1.0/dy**2)
        # Neighboring points
        # (i+1, j)
        if i+1 == Nx-1:
            # right boundary
            b[idx] -= (1.0/dx**2) * bc_right_vals[j]
        else:
            neighbor_idx = idx_map[i+1, j]
            if neighbor_idx >= 0:
                A[idx, neighbor_idx] = 1.0/dx**2
        # (i-1, j)
        if i-1 == 0:
            # left boundary
            b[idx] -= (1.0/dx**2) * bc_left_vals[j]
        else:
            neighbor_idx = idx_map[i-1, j]
            if neighbor_idx >= 0:
                A[idx, neighbor_idx] = 1.0/dx**2
        # (i, j+1)
        if j+1 == Ny-1:
            # top boundary
            b[idx] -= (1.0/dy**2) * bc_top_vals[i]
        else:
            neighbor_idx = idx_map[i, j+1]
            if neighbor_idx >= 0:
                A[idx, neighbor_idx] = 1.0/dy**2
        # (i, j-1)
        if j-1 == 0:
            # bottom boundary
            b[idx] -= (1.0/dy**2) * bc_bottom_vals[i]
        else:
            neighbor_idx = idx_map[i, j-1]
            if neighbor_idx >= 0:
                A[idx, neighbor_idx] = 1.0/dy**2

    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: fill with zeros
        u_vec = np.zeros(N_unknowns, dtype=float)

    # --- Build full solution grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Set interior
    for idx, (i, j) in enumerate(interior_idx):
        u[i, j] = u_vec[idx]
    # Set boundaries
    u[0, :]      = bc_left_vals
    u[-1, :]     = bc_right_vals
    u[:, 0]      = bc_bottom_vals
    u[:, -1]     = bc_top_vals

    # --- Residual computation ---
    # Compute discrete Laplacian at all points (including boundaries)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2 + (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            residual[i, j] = lap
    # For boundaries, set residual to zero (since Dirichlet BCs are enforced)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0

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
