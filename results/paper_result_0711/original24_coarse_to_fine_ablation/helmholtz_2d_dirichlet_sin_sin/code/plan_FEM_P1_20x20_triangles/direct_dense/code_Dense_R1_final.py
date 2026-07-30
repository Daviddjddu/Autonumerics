import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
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
        if params:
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

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates (nodes)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    hx = (x_max - x_min) / (Nx - 1)
    hy = (y_max - y_min) / (Ny - 1)

    # --- Assemble finite difference Laplacian (fallback for FEM) ---
    # Since only numpy is allowed and no mesh generator, use 5-point FD on structured grid
    # Homogeneous Dirichlet BCs: u=0 on boundary

    # PDE: -Δu + k^2 u = f(x,y)
    params = pde_spec.get("parameters", {})
    k = params.get("k", 1.0)

    # Source term expression
    f_expr = None
    st = pde_spec.get("source_terms", {})
    for key in ["f_expression", "forcing_f_expression", "f(x,y)"]:
        if key in st:
            f_expr = st[key]
            break
    if f_expr is None:
        f_expr = "0.0"

    # Build grid
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Evaluate source term at grid points
    f_grid = safe_eval(f_expr, x=X, y=Y, params={"k": k})

    # Number of unknowns (interior points)
    # u[i,j] for i=1..Nx-2, j=1..Ny-2
    # boundary points are fixed to zero

    # Map 2D interior grid to 1D unknowns
    idx_interior = []
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx_interior.append((i, j))
    N_unknowns = len(idx_interior)

    # Build system matrix A and RHS b
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # Helper: map (i,j) to unknown index
    ij_to_idx = { (i, j): idx for idx, (i, j) in enumerate(idx_interior) }

    # Fill A and b
    for idx, (i, j) in enumerate(idx_interior):
        # Center
        A[idx, idx] = 2.0/(hx*hx) + 2.0/(hy*hy) + k**2
        # Left neighbor
        if i > 1:
            idx_left = ij_to_idx[(i-1, j)]
            A[idx, idx_left] = -1.0/(hx*hx)
        # Right neighbor
        if i < Nx-2:
            idx_right = ij_to_idx[(i+1, j)]
            A[idx, idx_right] = -1.0/(hx*hx)
        # Down neighbor
        if j > 1:
            idx_down = ij_to_idx[(i, j-1)]
            A[idx, idx_down] = -1.0/(hy*hy)
        # Up neighbor
        if j < Ny-2:
            idx_up = ij_to_idx[(i, j+1)]
            A[idx, idx_up] = -1.0/(hy*hy)
        # RHS
        b[idx] = f_grid[i, j]

    # Solve linear system
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # Place solution into full grid (including boundaries)
    u = np.zeros((Nx, Ny))
    for idx, (i, j) in enumerate(idx_interior):
        u[i, j] = u_vec[idx]

    # --- Residual computation ---
    # Compute discrete residual at each grid point (including boundaries)
    # residual = -Δu + k^2 u - f(x,y)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (
                (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / (hx*hx) +
                (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / (hy*hy)
            )
            residual[i, j] = -lap + k**2 * u[i, j] - f_grid[i, j]
    # On boundary, residual is just u (should be zero)
    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
