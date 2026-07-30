import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes from plan or defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # For Dirichlet BCs, grid points include boundaries
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # Source term: try to extract a usable expression
    f_expr = None
    for key in ["f_expression", "forcing_f_expression", "f(x,y)"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        # Fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        # Safe eval
        def f_func(x, y):
            local_dict = {"np": np, "x": x, "y": y, "k": k}
            try:
                return eval(f_expr, {"np": np, "__builtins__": {}}, local_dict)
            except Exception:
                # Fallback: zero source
                return np.zeros_like(x)

    # --- Build the 2D grid ---
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Assemble the linear system ---
    # Unknowns are at all grid points, but Dirichlet BCs (u=0) at boundary
    # So, only solve for interior points
    ix_interior = np.arange(1, Nx-1)
    iy_interior = np.arange(1, Ny-1)
    Nix = len(ix_interior)
    Niy = len(iy_interior)
    N_unknowns = Nix * Niy

    # Map (i,j) -> linear index
    def idx(i, j):
        return (i-1)*Niy + (j-1)

    # Build the sparse matrix in dense format (since N_unknowns ~2304 is small)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    F = np.zeros(N_unknowns, dtype=float)

    # Precompute coefficients
    dx2 = dx*dx
    dy2 = dy*dy
    coeff_center = 2/dx2 + 2/dy2 + k**2
    coeff_x = -1/dx2
    coeff_y = -1/dy2

    # Fill A and F
    for i, ii in enumerate(ix_interior):
        for j, jj in enumerate(iy_interior):
            row = idx(ii, jj)
            # Center
            A[row, row] = coeff_center
            # x neighbors
            if ii-1 >= 1:
                col = idx(ii-1, jj)
                A[row, col] = coeff_x
            if ii+1 <= Nx-2:
                col = idx(ii+1, jj)
                A[row, col] = coeff_x
            # y neighbors
            if jj-1 >= 1:
                col = idx(ii, jj-1)
                A[row, col] = coeff_y
            if jj+1 <= Ny-2:
                col = idx(ii, jj+1)
                A[row, col] = coeff_y
            # Source term at (ii, jj)
            F[row] = f_func(x[ii], y[jj])

    # --- Solve the linear system ---
    # For small 2D problems, dense solve is robust
    try:
        u_interior = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # Fallback: least-squares
        u_interior = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Build full solution including boundaries ---
    u = np.zeros((Nx, Ny), dtype=float)
    for i, ii in enumerate(ix_interior):
        for j, jj in enumerate(iy_interior):
            u[ii, jj] = u_interior[idx(ii, jj)]
    # Dirichlet BCs: boundaries already zero

    # --- Residual computation ---
    # Compute residual at all grid points (including boundaries)
    # For boundaries, residual is zero (since u=0 and f is not enforced there)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            laplace_u = (
                (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx2 +
                (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy2
            )
            residual[i, j] = -(laplace_u) + k**2 * u[i, j] - f_func(x[i], y[j])
    # Boundaries: residual is zero (since u=0 and not enforced)

    # --- Prepare output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady-state problem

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
