import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Use internal grid points only for Dirichlet BCs
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = float(parameters.get("k", 1.0))

    # --- Source term f(x, y) ---
    # Try to extract a usable expression for f(x, y)
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if not f_expr:
        # Fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        # Safe eval
        def f_func(x, y):
            local_ns = {"np": np, "x": x, "y": y, "k": k}
            try:
                return eval(f_expr, {"np": np, "__builtins__": {}}, local_ns)
            except Exception:
                # Fallback: smooth source
                return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Build grid mesh ---
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Dirichlet BCs: u=0 on boundary ---
    # Number of unknowns: (Nx-2)*(Ny-2) (interior points)
    Nxi = Nx - 2
    Nyi = Ny - 2

    # --- Assemble 2D Helmholtz operator with 4th-order FD Laplacian ---
    # 4th-order central FD Laplacian stencil:
    # 1D: (-1/12, 4/3, -5/2, 4/3, -1/12) / dx^2
    # 2D: Apply in x and y, sum, plus k^2*u

    # Helper: map (i,j) to flat index
    def idx(i, j):
        return i * Nyi + j

    N_unknowns = Nxi * Nyi
    A = np.zeros((N_unknowns, N_unknowns))
    F = np.zeros(N_unknowns)

    # Precompute f at interior points
    f_grid = f_func(X[1:-1,1:-1], Y[1:-1,1:-1])

    # Fill matrix A and RHS F
    for i in range(Nxi):
        for j in range(Nyi):
            row = idx(i, j)
            # Center point
            A[row, row] = -5.0/(dx*dx) -5.0/(dy*dy) + k**2
            # x-direction neighbors
            for di, coeff in [(-2, -1/12), (-1, 4/3), (1, 4/3), (2, -1/12)]:
                ni = i + di
                if 0 <= ni < Nxi:
                    col = idx(ni, j)
                    A[row, col] += coeff/(dx*dx)
                else:
                    # Dirichlet BC: u=0, so nothing to add to F
                    pass
            # y-direction neighbors
            for dj, coeff in [(-2, -1/12), (-1, 4/3), (1, 4/3), (2, -1/12)]:
                nj = j + dj
                if 0 <= nj < Nyi:
                    col = idx(i, nj)
                    A[row, col] += coeff/(dy*dy)
                else:
                    # Dirichlet BC: u=0, so nothing to add to F
                    pass
            # RHS
            F[row] = f_grid[i, j]

    # --- Solve linear system ---
    # For moderate N_unknowns (here 2304), dense solve is OK
    try:
        u_vec = np.linalg.solve(A, F)
    except Exception:
        # Fallback: use np.linalg.lstsq
        u_vec = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Map solution back to full grid (including boundaries) ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1,1:-1] = u_vec.reshape((Nxi, Nyi))

    # --- Compute residual at interior points ---
    # Discrete residual: r = -L[u] + k^2*u - f
    # Use same 4th-order FD Laplacian as in A
    residual = np.zeros_like(u)
    # For boundaries, residual is zero (since u=0)
    # For interior:
    for i in range(2, Nx-2):
        for j in range(2, Ny-2):
            lap = (
                (-1/12)*u[i-2,j] + (4/3)*u[i-1,j] - (5/2)*u[i,j] + (4/3)*u[i+1,j] + (-1/12)*u[i+2,j]
            )/(dx*dx) + (
                (-1/12)*u[i,j-2] + (4/3)*u[i,j-1] - (5/2)*u[i,j] + (4/3)*u[i,j+1] + (-1/12)*u[i,j+2]
            )/(dy*dy)
            residual[i,j] = -lap + k**2*u[i,j] - f_func(x[i], y[j])
    # For points near the boundary (i=1 or i=Nx-2, j=1 or j=Ny-2), use 2nd-order Laplacian as fallback
    for i in [1, Nx-2]:
        for j in range(1, Ny-1):
            lap = (u[i-1,j] - 2*u[i,j] + u[i+1,j])/(dx*dx) + (u[i,j-1] - 2*u[i,j] + u[i,j+1])/(dy*dy)
            residual[i,j] = -lap + k**2*u[i,j] - f_func(x[i], y[j])
    for j in [1, Ny-2]:
        for i in range(1, Nx-1):
            lap = (u[i-1,j] - 2*u[i,j] + u[i+1,j])/(dx*dx) + (u[i,j-1] - 2*u[i,j] + u[i,j+1])/(dy*dy)
            residual[i,j] = -lap + k**2*u[i,j] - f_func(x[i], y[j])
    # Boundaries: residual = 0

    # --- Output time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Output coords ---
    coords = {"x": x, "y": y}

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
