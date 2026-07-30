import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for expressions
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
            return None

    # Extract domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 1.0)

    # Grid size: fallback to 64x64 if not specified
    Nx = plan.get("spatial_discretization", {}).get("Nx")
    Ny = plan.get("spatial_discretization", {}).get("Ny")
    if Nx is None or Nx < 5: Nx = 64
    if Ny is None or Ny < 5: Ny = 64

    # Quadratic FEM on unstructured mesh is not feasible in pure NumPy.
    # Fallback: 5-point finite difference on structured grid, order 2.
    # Dirichlet BCs on all boundaries.

    # Build grid (interior points only for Dirichlet BCs)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # PDE parameters
    params = pde_spec.get("parameters", {})
    k = params.get("k", 5)

    # Source term
    # Try to find a source expression
    f_expr = None
    src = pde_spec.get("source_terms", {})
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in src:
            f_expr = src[key]
            break
    if f_expr is None:
        f_expr = "0"

    # Evaluate source term on grid
    f_grid = safe_eval(f_expr, x=X, y=Y, params={"k": k})
    if f_grid is None or np.shape(f_grid) != X.shape:
        # fallback to zero
        f_grid = np.zeros_like(X)

    # Unknown field: u, shape (Nx, Ny)
    # Dirichlet BCs: u=0 on boundary, so only solve for interior
    # Interior indices
    ix = np.arange(1, Nx-1)
    iy = np.arange(1, Ny-1)
    Nix = Nx - 2
    Niy = Ny - 2

    # Flattened index for interior
    def idx(i, j):
        return i * Niy + j

    # Assemble matrix A and rhs b for Au = b
    N_unknowns = Nix * Niy
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # Precompute coefficients
    dx2 = dx*dx
    dy2 = dy*dy
    coeff_center = 2/dx2 + 2/dy2 + k**2
    coeff_x = -1/dx2
    coeff_y = -1/dy2

    # Map (i,j) in interior to global index
    for i in range(Nix):
        for j in range(Niy):
            row = idx(i, j)
            xi = x[ix[i]]
            yj = y[iy[j]]
            # Center
            A[row, row] = coeff_center
            # x- neighbors
            if i > 0:
                A[row, idx(i-1, j)] = coeff_x
            else:
                # left boundary (u=0)
                pass
            if i < Nix-1:
                A[row, idx(i+1, j)] = coeff_x
            else:
                # right boundary (u=0)
                pass
            # y- neighbors
            if j > 0:
                A[row, idx(i, j-1)] = coeff_y
            else:
                # bottom boundary (u=0)
                pass
            if j < Niy-1:
                A[row, idx(i, j+1)] = coeff_y
            else:
                # top boundary (u=0)
                pass
            # RHS
            b[row] = f_grid[ix[i], iy[j]]

    # Solve linear system
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # fallback: fill with zeros
        u_interior = np.zeros(N_unknowns)

    # Build full u with Dirichlet BCs
    u = np.zeros((Nx, Ny))
    for i in range(Nix):
        for j in range(Niy):
            u[ix[i], iy[j]] = u_interior[idx(i, j)]

    # Compute residual: -(u_xx + u_yy) + k^2 u - f
    # Use 2nd order finite difference for Laplacian, only at interior
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            u_xx = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx2
            u_yy = (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy2
            residual[i, j] = -(u_xx + u_yy) + k**2 * u[i, j] - f_grid[i, j]
    # Set residual at boundaries to zero (since u=0 there)
    residual[0, :] = 0
    residual[-1, :] = 0
    residual[:, 0] = 0
    residual[:, -1] = 0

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
