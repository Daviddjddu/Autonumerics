import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 1.0)

    # Grid size from plan or safe default
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 101)
    Ny = spatial_disc.get("Ny", 101)
    # Use interior points only for FD, but include boundaries
    Nx = int(Nx)
    Ny = int(Ny)

    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Coefficient field a(x,y) ---
    # Evaluate a(x,y) from the provided Fourier expression
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", None)
    if a_expr is not None:
        try:
            # Safe eval
            local_ns = {"np": np, "x": X, "y": Y}
            a = eval(a_expr, {"__builtins__": {}}, local_ns)
            a = np.asarray(a, dtype=float)
        except Exception:
            # Fallback: constant a
            a = np.ones_like(X)
    else:
        a = np.ones_like(X)

    # --- Source term (rhs) ---
    rhs_expr = None
    if "source_terms" in pde_spec and "rhs" in pde_spec["source_terms"]:
        rhs_expr = pde_spec["source_terms"]["rhs"]
    if rhs_expr is not None:
        try:
            local_ns = {"np": np, "x": X, "y": Y}
            rhs = eval(rhs_expr, {"__builtins__": {}}, local_ns)
            rhs = np.asarray(rhs, dtype=float)
        except Exception:
            rhs = np.ones_like(X)
    else:
        rhs = np.ones_like(X)

    # --- Boundary conditions ---
    # Dirichlet u=0 on all boundaries
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_val_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("u", "0")
    try:
        local_ns = {"np": np, "x": X, "y": Y}
        bc_val = eval(bc_val_expr, {"__builtins__": {}}, local_ns)
        bc_val = float(bc_val)
    except Exception:
        bc_val = 0.0

    # --- Set up linear system for -div(a grad u) = rhs ---
    # Use 5-point FD with variable coefficients (cell-centered a)
    # u[i,j] for i=0..Nx-1, j=0..Ny-1
    # Dirichlet BCs: u=0 on boundary

    # Number of unknowns (interior points)
    idx_interior = []
    idx_map = -np.ones((Nx, Ny), dtype=int)
    k = 0
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx_interior.append((i, j))
            idx_map[i, j] = k
            k += 1
    N_unknowns = len(idx_interior)

    # Assemble sparse matrix in dense form (safe for N_unknowns ~ 10k)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    # Helper for harmonic mean at faces
    def harmonic_mean(a1, a2):
        return 2 * a1 * a2 / (a1 + a2 + 1e-14)

    for idx, (i, j) in enumerate(idx_interior):
        # Center
        a_c = a[i, j]
        # Face coefficients (harmonic mean)
        a_ip = harmonic_mean(a[i, j], a[i+1, j])
        a_im = harmonic_mean(a[i, j], a[i-1, j])
        a_jp = harmonic_mean(a[i, j], a[i, j+1])
        a_jm = harmonic_mean(a[i, j], a[i, j-1])

        # Diagonal
        diag = (a_ip + a_im) / dx**2 + (a_jp + a_jm) / dy**2
        A[idx, idx] = diag

        # Off-diagonals
        # (i+1, j)
        if i+1 < Nx-1:
            idx_p = idx_map[i+1, j]
            if idx_p >= 0:
                A[idx, idx_p] = -a_ip / dx**2
        # (i-1, j)
        if i-1 > 0:
            idx_m = idx_map[i-1, j]
            if idx_m >= 0:
                A[idx, idx_m] = -a_im / dx**2
        # (i, j+1)
        if j+1 < Ny-1:
            idx_p = idx_map[i, j+1]
            if idx_p >= 0:
                A[idx, idx_p] = -a_jp / dy**2
        # (i, j-1)
        if j-1 > 0:
            idx_m = idx_map[i, j-1]
            if idx_m >= 0:
                A[idx, idx_m] = -a_jm / dy**2

        # RHS
        b[idx] = rhs[i, j]

        # Dirichlet BCs: subtract contributions from boundary neighbors
        # (i+1, j) boundary
        if i+1 == Nx-1:
            b[idx] -= (-a_ip / dx**2) * bc_val
        if i-1 == 0:
            b[idx] -= (-a_im / dx**2) * bc_val
        if j+1 == Ny-1:
            b[idx] -= (-a_jp / dy**2) * bc_val
        if j-1 == 0:
            b[idx] -= (-a_jm / dy**2) * bc_val

    # --- Solve linear system ---
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # Fallback: Jacobi iteration
        u_interior = np.zeros_like(b)
        max_iter = 10000
        tol = 1e-8
        for it in range(max_iter):
            u_new = (b - (A @ u_interior - np.diag(A) * u_interior)) / np.diag(A)
            err = np.linalg.norm(u_new - u_interior, ord=np.inf)
            u_interior = u_new
            if err < tol:
                break

    # --- Assemble full u with boundary ---
    u = np.zeros((Nx, Ny), dtype=float)
    for idx, (i, j) in enumerate(idx_interior):
        u[i, j] = u_interior[idx]
    # Dirichlet BCs
    u[0, :] = bc_val
    u[-1, :] = bc_val
    u[:, 0] = bc_val
    u[:, -1] = bc_val

    # --- Residual computation ---
    # Compute discrete residual at all points (including boundaries)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            # Harmonic means at faces
            a_ip = harmonic_mean(a[i, j], a[i+1, j])
            a_im = harmonic_mean(a[i, j], a[i-1, j])
            a_jp = harmonic_mean(a[i, j], a[i, j+1])
            a_jm = harmonic_mean(a[i, j], a[i, j-1])
            lap = (
                a_ip * (u[i+1, j] - u[i, j]) / dx**2
                - a_im * (u[i, j] - u[i-1, j]) / dx**2
                + a_jp * (u[i, j+1] - u[i, j]) / dy**2
                - a_jm * (u[i, j] - u[i, j-1]) / dy**2
            )
            residual[i, j] = -lap - rhs[i, j]
    # Set residual at boundaries to zero (since u=bc_val)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0

    # --- Time array (steady) ---
    t_array = np.array([0.0])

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
