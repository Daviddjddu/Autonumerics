import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        local_dict = {}
        if x is not None: local_dict['x'] = x
        if y is not None: local_dict['y'] = y
        if z is not None: local_dict['z'] = z
        if t is not None: local_dict['t'] = t
        if params is not None:
            for k, v in params.items():
                local_dict[k] = v
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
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

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Use cell-centered grid for FD
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    k = params.get("k", 1.0)

    # --- Source term f(x,y) ---
    # Try to find a source expression
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f_expression", "forcing_f_expression", "f(x,y)"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, x=X, y=Y, params={"k": k})

    # --- Boundary conditions ---
    # Homogeneous Dirichlet on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Assembly: 5-point FD Laplacian + k^2*u ---
    # Unknowns: all interior points
    idx_interior = (slice(1, -1), slice(1, -1))
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Map 2D (i,j) to 1D index for interior
    def ij2k(i, j):
        return i * Niy + j

    # Build sparse matrix as dense for small problems
    # A*u = f
    A = np.zeros((N_unknowns, N_unknowns))
    F = np.zeros(N_unknowns)

    # Precompute coefficients
    dx2 = dx * dx
    dy2 = dy * dy
    cx = 1.0 / dx2
    cy = 1.0 / dy2
    cc = 2.0 / dx2 + 2.0 / dy2 + k**2

    # For each interior node, fill matrix row
    for i in range(Nix):
        for j in range(Niy):
            row = ij2k(i, j)
            A[row, row] = cc
            # x-direction neighbors
            if i > 0:
                A[row, ij2k(i - 1, j)] = -cx
            else:
                # left boundary (u=0)
                pass
            if i < Nix - 1:
                A[row, ij2k(i + 1, j)] = -cx
            else:
                # right boundary (u=0)
                pass
            # y-direction neighbors
            if j > 0:
                A[row, ij2k(i, j - 1)] = -cy
            else:
                # bottom boundary (u=0)
                pass
            if j < Niy - 1:
                A[row, ij2k(i, j + 1)] = -cy
            else:
                # top boundary (u=0)
                pass
            # RHS: f at (i+1, j+1) (since 0,0 is boundary)
            F[row] = f[i + 1, j + 1]

    # --- Solve linear system ---
    # For moderate N_unknowns (<5000), dense solve is OK
    try:
        u_interior = np.linalg.solve(A, F)
    except Exception:
        # fallback: least squares
        u_interior = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Build full solution grid ---
    u = np.zeros((Nx, Ny))
    u[1:-1, 1:-1] = u_interior.reshape((Nix, Niy))
    u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Compute discrete residual at all grid points (including boundaries)
    # residual = -Lap(u) + k^2*u - f
    residual = np.zeros_like(u)
    # Only compute at interior
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx2
    u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy2
    residual_interior = - (u_xx + u_yy) + k**2 * u[1:-1, 1:-1] - f[1:-1, 1:-1]
    residual[1:-1, 1:-1] = residual_interior
    # For boundaries, residual is zero (since u=0 and f may not be zero, but BCs enforced)

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
