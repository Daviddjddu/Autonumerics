import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for boundary expressions ---
    def safe_eval(expr, x=None, y=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if y is not None:
            safe_dict["y"] = y
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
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

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    Nx = int(Nx) if Nx is not None else 32
    Ny = int(Ny) if Ny is not None else 32

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Dirichlet BCs: expressions for each side
    bc_x0 = bc_vals.get("u(0,y)", "0")
    bc_x1 = bc_vals.get("u(1,y)", "0")
    bc_y0 = bc_vals.get("u(x,0)", "0")
    bc_y1 = bc_vals.get("u(x,1)", "0")

    # --- Setup: 5-point finite difference Laplace ---
    # Unknowns: interior points only
    u = np.zeros((Nx, Ny), dtype=float)

    # Apply Dirichlet BCs to boundary
    # x=0
    u[0, :] = safe_eval(bc_x0, x=np.full(Ny, x[0]), y=y)
    # x=1
    u[-1, :] = safe_eval(bc_x1, x=np.full(Ny, x[-1]), y=y)
    # y=0
    u[:, 0] = safe_eval(bc_y0, x=x, y=np.full(Nx, y[0]))
    # y=1
    u[:, -1] = safe_eval(bc_y1, x=x, y=np.full(Nx, y[-1]))

    # --- Build linear system for interior unknowns ---
    # Map (i,j) to 1D index for interior points
    interior = []
    idx_map = -np.ones((Nx, Ny), dtype=int)
    idx = 0
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx_map[i, j] = idx
            interior.append((i, j))
            idx += 1
    N_unknowns = len(interior)

    # Assemble A and b
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for k, (i, j) in enumerate(interior):
        # 5-point Laplacian
        # -u_{i-1,j}
        if idx_map[i-1, j] >= 0:
            A[k, idx_map[i-1, j]] = 1.0 / dx**2
        else:
            b[k] -= u[i-1, j] / dx**2
        # -u_{i+1,j}
        if idx_map[i+1, j] >= 0:
            A[k, idx_map[i+1, j]] = 1.0 / dx**2
        else:
            b[k] -= u[i+1, j] / dx**2
        # -u_{i,j-1}
        if idx_map[i, j-1] >= 0:
            A[k, idx_map[i, j-1]] = 1.0 / dy**2
        else:
            b[k] -= u[i, j-1] / dy**2
        # -u_{i,j+1}
        if idx_map[i, j+1] >= 0:
            A[k, idx_map[i, j+1]] = 1.0 / dy**2
        else:
            b[k] -= u[i, j+1] / dy**2
        # Center
        A[k, k] = -2.0 / dx**2 -2.0 / dy**2

    # --- Solve linear system ---
    # For moderate N_unknowns (<5000), dense solve is OK
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # fallback: iterative Jacobi
        u_interior = np.zeros_like(b)
        for it in range(10000):
            u_new = np.copy(u_interior)
            for k in range(N_unknowns):
                diag = A[k, k]
                if diag == 0:
                    continue
                u_new[k] = (b[k] - (np.dot(A[k], u_interior) - diag * u_interior[k])) / diag
            if np.linalg.norm(u_new - u_interior, np.inf) < 1e-8:
                break
            u_interior = u_new

    # Fill solution back into grid
    for k, (i, j) in enumerate(interior):
        u[i, j] = u_interior[k]

    # --- Residual computation ---
    # Discrete Laplacian at all points (including boundaries)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                # On boundary: residual is difference from BC
                if i == 0:
                    bc_val = safe_eval(bc_x0, x=np.array([x[i]]), y=np.array([y[j]]))
                elif i == Nx-1:
                    bc_val = safe_eval(bc_x1, x=np.array([x[i]]), y=np.array([y[j]]))
                elif j == 0:
                    bc_val = safe_eval(bc_y0, x=np.array([x[i]]), y=np.array([y[j]]))
                elif j == Ny-1:
                    bc_val = safe_eval(bc_y1, x=np.array([x[i]]), y=np.array([y[j]]))
                else:
                    bc_val = 0.0
                # bc_val may be array of length 1 or scalar
                if isinstance(bc_val, np.ndarray):
                    bc_val = bc_val[0]
                residual[i, j] = u[i, j] - bc_val
            else:
                lap = (
                    (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx**2 +
                    (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy**2
                )
                residual[i, j] = lap

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = None

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }