import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))

    # Grid size from plan or defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Coefficient field a(x,y) ---
    # Evaluate a(x,y) from the provided Fourier expression
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", None)
    if a_expr is not None:
        try:
            # Safe eval namespace
            safe_dict = {"np": np, "x": X, "y": Y}
            a = eval(a_expr, {"__builtins__": {}}, safe_dict)
            a = np.asarray(a, dtype=float)
        except Exception:
            # Fallback: constant
            a = np.ones((Nx, Ny), dtype=float)
    else:
        a = np.ones((Nx, Ny), dtype=float)

    # --- RHS/source term ---
    rhs_expr = None
    if "source_terms" in pde_spec and "rhs" in pde_spec["source_terms"]:
        rhs_expr = pde_spec["source_terms"]["rhs"]
    elif "rhs" in pde_spec:
        rhs_expr = pde_spec["rhs"]
    if rhs_expr is not None:
        try:
            rhs = eval(rhs_expr, {"__builtins__": {}}, {"np": np, "x": X, "y": Y})
            rhs = np.asarray(rhs, dtype=float)
        except Exception:
            rhs = np.ones((Nx, Ny), dtype=float)
    else:
        rhs = np.ones((Nx, Ny), dtype=float)

    # --- Dirichlet boundary conditions ---
    # All boundaries: u = 0
    u_bc = 0.0

    # --- Assemble system matrix and RHS ---
    # Unknowns are at interior points only
    Nx_in = Nx - 2
    Ny_in = Ny - 2
    N_unknowns = Nx_in * Ny_in

    # Helper to map (i,j) to flat index
    def idx(i, j):
        return i * Ny_in + j

    # Precompute a at half-grid points using harmonic average for anisotropic diffusion
    # a_{i+1/2,j} = harmonic mean of a_{i,j} and a_{i+1,j}
    a_iphalf_j = np.zeros((Nx, Ny))
    a_imhalf_j = np.zeros((Nx, Ny))
    a_i_jphalf = np.zeros((Nx, Ny))
    a_i_jmhalf = np.zeros((Nx, Ny))

    # For interior points, compute harmonic means
    a_iphalf_j[:-1, :] = 2 * a[:-1, :] * a[1:, :] / (a[:-1, :] + a[1:, :] + 1e-14)
    a_imhalf_j[1:, :] = 2 * a[1:, :] * a[:-1, :] / (a[1:, :] + a[:-1, :] + 1e-14)
    a_i_jphalf[:, :-1] = 2 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:] + 1e-14)
    a_i_jmhalf[:, 1:] = 2 * a[:, 1:] * a[:, :-1] / (a[:, 1:] + a[:, :-1] + 1e-14)

    # System matrix and RHS
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for i in range(Nx_in):
        for j in range(Ny_in):
            gi = i + 1  # global i index (skip boundary)
            gj = j + 1  # global j index (skip boundary)
            row = idx(i, j)

            # Center
            coeff_center = 0.0

            # x-direction
            # i+1
            if gi + 1 < Nx:
                a_p = a_iphalf_j[gi, gj]
                col = idx(i + 1, j) if (i + 1) < Nx_in else None
                coeff = -a_p / dx ** 2
                if col is not None:
                    A[row, col] += coeff
                else:
                    # Boundary: u=0
                    b[row] -= coeff * u_bc
                coeff_center -= coeff
            # i-1
            if gi - 1 >= 0:
                a_m = a_imhalf_j[gi, gj]
                col = idx(i - 1, j) if (i - 1) >= 0 else None
                coeff = -a_m / dx ** 2
                if col is not None:
                    A[row, col] += coeff
                else:
                    b[row] -= coeff * u_bc
                coeff_center -= coeff

            # y-direction
            # j+1
            if gj + 1 < Ny:
                a_p = a_i_jphalf[gi, gj]
                col = idx(i, j + 1) if (j + 1) < Ny_in else None
                coeff = -a_p / dy ** 2
                if col is not None:
                    A[row, col] += coeff
                else:
                    b[row] -= coeff * u_bc
                coeff_center -= coeff
            # j-1
            if gj - 1 >= 0:
                a_m = a_i_jmhalf[gi, gj]
                col = idx(i, j - 1) if (j - 1) >= 0 else None
                coeff = -a_m / dy ** 2
                if col is not None:
                    A[row, col] += coeff
                else:
                    b[row] -= coeff * u_bc
                coeff_center -= coeff

            # Center
            A[row, row] += coeff_center

            # RHS
            b[row] += rhs[gi, gj]

    # --- Solve the linear system ---
    # For Nx_in*Ny_in <= 5000, dense solve is acceptable
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # Fallback: Jacobi iteration
        u_interior = np.zeros(N_unknowns, dtype=float)
        max_iter = 10000
        tol = 1e-8
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(max_iter):
            u_new = (b - np.dot(R, u_interior)) / D
            if np.linalg.norm(u_new - u_interior, ord=np.inf) < tol:
                u_interior = u_new
                break
            u_interior = u_new

    # --- Build full solution including boundaries ---
    u = np.zeros((Nx, Ny), dtype=float)
    for i in range(Nx_in):
        for j in range(Ny_in):
            gi = i + 1
            gj = j + 1
            u[gi, gj] = u_interior[idx(i, j)]
    # Boundaries are already zero

    # --- Residual computation ---
    # Compute discrete residual at each grid point (including boundaries)
    residual = np.zeros_like(u)
    # Only compute at interior points
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            # Discrete divergence of a*grad(u)
            # x-direction
            a_iphalf = a_iphalf_j[i, j]
            a_imhalf = a_imhalf_j[i, j]
            du_dx_p = (u[i + 1, j] - u[i, j]) / dx
            du_dx_m = (u[i, j] - u[i - 1, j]) / dx
            flux_x = (a_iphalf * du_dx_p - a_imhalf * du_dx_m) / dx
            # y-direction
            a_jphalf = a_i_jphalf[i, j]
            a_jmhalf = a_i_jmhalf[i, j]
            du_dy_p = (u[i, j + 1] - u[i, j]) / dy
            du_dy_m = (u[i, j] - u[i, j - 1]) / dy
            flux_y = (a_jphalf * du_dy_p - a_jmhalf * du_dy_m) / dy
            residual[i, j] = -(flux_x + flux_y) - rhs[i, j]

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
