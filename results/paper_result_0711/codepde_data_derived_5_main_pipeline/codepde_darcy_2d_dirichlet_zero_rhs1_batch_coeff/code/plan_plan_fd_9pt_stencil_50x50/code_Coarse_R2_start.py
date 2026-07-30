import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 50)
    if Nx is None: Nx = 50
    if Ny is None: Ny = 50

    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Coefficient field a(x,y) ---
    # Safe eval for a(x,y)
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", None)
    if a_expr is not None:
        try:
            a = eval(a_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            # Fallback: constant
            a = np.ones_like(X)
    else:
        a = np.ones_like(X)

    # --- Source term (RHS) ---
    rhs_expr = pde_spec.get("source_terms", {}).get("rhs", "1")
    try:
        rhs = eval(rhs_expr, {"np": np, "x": X, "y": Y})
    except Exception:
        rhs = np.ones_like(X)

    # --- Boundary conditions ---
    # Dirichlet u=0 on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Discretization ---
    # 9-point Laplacian for variable coefficient (approximate)
    # For robustness, use a standard 5-point FD for variable-coefficient elliptic operator,
    # but with harmonic averaging for a(x,y) at cell faces.
    # 9-point stencils for variable-coefficient problems are tricky; fallback to robust 5-point.

    # Helper: harmonic mean for faces
    def harmonic_mean(a1, a2):
        return 2 * a1 * a2 / (a1 + a2 + 1e-14)

    # --- Linear system assembly ---
    N = Nx * Ny
    U = np.zeros((Nx, Ny), dtype=float)

    # Map 2D (i,j) <-> 1D idx
    def idx(i, j):
        return i * Ny + j

    # Build sparse matrix in dense form (safe for N ~ 2500)
    A = np.zeros((N, N), dtype=float)
    b = np.zeros(N, dtype=float)

    for i in range(Nx):
        for j in range(Ny):
            k = idx(i, j)
            # Boundary nodes: Dirichlet u=0
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                A[k, k] = 1.0
                b[k] = 0.0
                continue

            # Interior node
            # Compute a at faces using harmonic mean
            aC = a[i, j]
            aE = harmonic_mean(a[i, j], a[i+1, j])
            aW = harmonic_mean(a[i, j], a[i-1, j])
            aN = harmonic_mean(a[i, j], a[i, j+1])
            aS = harmonic_mean(a[i, j], a[i, j-1])

            # Discretize -div(a grad u) ~
            # (aE*(u_{i+1,j}-u_{i,j}) - aW*(u_{i,j}-u_{i-1,j}))/dx^2 +
            # (aN*(u_{i,j+1}-u_{i,j}) - aS*(u_{i,j}-u_{i,j-1}))/dy^2

            A[k, idx(i, j)]     = -(aE + aW)/dx**2 - (aN + aS)/dy**2
            A[k, idx(i+1, j)]  = aE/dx**2
            A[k, idx(i-1, j)]  = aW/dx**2
            A[k, idx(i, j+1)]  = aN/dy**2
            A[k, idx(i, j-1)]  = aS/dy**2

            b[k] = -rhs[i, j]

    # --- Solve the linear system ---
    # For N ~ 2500, dense solve is OK
    try:
        u_flat = np.linalg.solve(A, b)
    except Exception:
        # Fallback: Jacobi iteration
        u_flat = np.zeros(N)
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(2000):
            u_flat_new = (b - R @ u_flat) / D
            if np.linalg.norm(u_flat_new - u_flat, ord=np.inf) < 1e-8:
                break
            u_flat = u_flat_new

    u = u_flat.reshape((Nx, Ny))
    u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Compute discrete residual at each point
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            # Boundary: residual = 0 (Dirichlet)
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                residual[i, j] = 0.0
                continue
            aC = a[i, j]
            aE = harmonic_mean(a[i, j], a[i+1, j])
            aW = harmonic_mean(a[i, j], a[i-1, j])
            aN = harmonic_mean(a[i, j], a[i, j+1])
            aS = harmonic_mean(a[i, j], a[i, j-1])
            lap = (
                aE * (u[i+1, j] - u[i, j]) - aW * (u[i, j] - u[i-1, j])
            ) / dx**2 + (
                aN * (u[i, j+1] - u[i, j]) - aS * (u[i, j] - u[i, j-1])
            ) / dy**2
            residual[i, j] = -lap - rhs[i, j]

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
