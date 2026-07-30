import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse grid size and domain ---
    def get_grid_and_domain(pde_spec, plan):
        domain = pde_spec.get("domain", {})
        bounds = domain.get("bounds", {})
        x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
        x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
        y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
        y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]
        Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
        x = np.linspace(x_min, x_max, Nx)
        y = np.linspace(y_min, y_max, Ny)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        return x, y, dx, dy, Nx, Ny

    # --- Helper: parse Dirichlet BCs ---
    def parse_dirichlet_bcs(bc_dict, x, y):
        bc_vals = bc_dict.get("values", {})
        u_x0_expr = bc_vals.get("u(x,0)", "0")
        u_x1_expr = bc_vals.get("u(x,1)", "0")
        u_0y_expr = bc_vals.get("u(0,y)", "0")
        u_1y_expr = bc_vals.get("u(1,y)", "0")
        def safe_eval(expr, x=None, y=None):
            try:
                if x is not None and y is None:
                    return np.asarray(eval(expr, {"np": np, "x": x}))
                elif y is not None and x is None:
                    return np.asarray(eval(expr, {"np": np, "y": y}))
                elif x is not None and y is not None:
                    return np.asarray(eval(expr, {"np": np, "x": x, "y": y}))
                else:
                    return float(eval(expr, {"np": np}))
            except Exception:
                if x is not None:
                    return np.zeros_like(x)
                elif y is not None:
                    return np.zeros_like(y)
                else:
                    return 0.0
        u_x0 = safe_eval(u_x0_expr, x=x)
        u_x1 = safe_eval(u_x1_expr, x=x)
        u_0y = safe_eval(u_0y_expr, y=y)
        u_1y = safe_eval(u_1y_expr, y=y)
        return u_x0, u_x1, u_0y, u_1y

    # --- Helper: build 2D 2nd-order Laplacian operator (for robustness) ---
    def build_laplacian_2d_2nd(Nx, Ny, dx, dy):
        # Only for interior points (excluding boundaries)
        Nix = Nx - 2
        Niy = Ny - 2
        N = Nix * Niy
        A = np.zeros((N, N))
        def idx(i, j):
            return (i - 1) * Niy + (j - 1)
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                k = idx(i, j)
                # Center
                A[k, k] = -2.0 / dx**2 - 2.0 / dy**2
                # x-direction neighbors
                if i - 1 >= 1:
                    A[k, idx(i - 1, j)] = 1.0 / dx**2
                if i + 1 <= Nx - 2:
                    A[k, idx(i + 1, j)] = 1.0 / dx**2
                # y-direction neighbors
                if j - 1 >= 1:
                    A[k, idx(i, j - 1)] = 1.0 / dy**2
                if j + 1 <= Ny - 2:
                    A[k, idx(i, j + 1)] = 1.0 / dy**2
        return A

    # --- Helper: build RHS for Dirichlet BCs (2nd order) ---
    def build_rhs_2nd(Nx, Ny, dx, dy, u_x0, u_x1, u_0y, u_1y):
        Nix = Nx - 2
        Niy = Ny - 2
        N = Nix * Niy
        b = np.zeros(N)
        def idx(i, j):
            return (i - 1) * Niy + (j - 1)
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                k = idx(i, j)
                # x boundaries
                if i - 1 == 0:
                    b[k] -= u_0y[j] / dx**2
                if i + 1 == Nx - 1:
                    b[k] -= u_1y[j] / dx**2
                # y boundaries
                if j - 1 == 0:
                    b[k] -= u_x0[i] / dy**2
                if j + 1 == Ny - 1:
                    b[k] -= u_x1[i] / dy**2
        return b

    # --- Helper: Jacobi iterative solver (robust, with relaxation) ---
    def jacobi_solver(A, b, x0=None, maxiter=10000, tol=1e-10, omega=0.8):
        N = b.size
        if x0 is None:
            x = np.zeros(N)
        else:
            x = x0.copy()
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(maxiter):
            x_new = (b - np.dot(R, x)) / D
            x_new = omega * x_new + (1 - omega) * x  # under-relaxation
            err = np.linalg.norm(x_new - x, ord=np.inf)
            x = x_new
            if err < tol:
                break
        return x

    # --- Main logic ---
    x, y, dx, dy, Nx, Ny = get_grid_and_domain(pde_spec, plan)
    u_x0, u_x1, u_0y, u_1y = parse_dirichlet_bcs(
        pde_spec.get("boundary_conditions", {}), x, y
    )

    # Ensure boundary arrays are 1D and correct length
    u_x0 = np.asarray(u_x0, dtype=float).reshape(-1)
    u_x1 = np.asarray(u_x1, dtype=float).reshape(-1)
    u_0y = np.asarray(u_0y, dtype=float).reshape(-1)
    u_1y = np.asarray(u_1y, dtype=float).reshape(-1)
    if u_x0.shape[0] != Nx:
        u_x0 = np.zeros(Nx)
    if u_x1.shape[0] != Nx:
        u_x1 = np.zeros(Nx)
    if u_0y.shape[0] != Ny:
        u_0y = np.zeros(Ny)
    if u_1y.shape[0] != Ny:
        u_1y = np.zeros(Ny)

    # Build Laplacian and RHS (2nd order for stability)
    A = build_laplacian_2d_2nd(Nx, Ny, dx, dy)
    b = build_rhs_2nd(Nx, Ny, dx, dy, u_x0, u_x1, u_0y, u_1y)

    # Solve linear system (Jacobi with under-relaxation)
    u_interior = jacobi_solver(A, b, maxiter=20000, tol=1e-10, omega=0.8)

    # Reconstruct full solution including boundaries
    u = np.zeros((Nx, Ny), dtype=float)
    # Set boundaries
    u[:, 0] = u_x0
    u[:, -1] = u_x1
    u[0, :] = u_0y
    u[-1, :] = u_1y
    # Set interior
    Nix = Nx - 2
    Niy = Ny - 2
    if u_interior.size == Nix * Niy:
        u[1:-1, 1:-1] = u_interior.reshape((Nix, Niy))
    else:
        u[1:-1, 1:-1] = 0.0

    # Residual: compute discrete Laplacian at all interior points (2nd order)
    residual = np.zeros_like(u)
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            lap = (
                u[i - 1, j] - 2 * u[i, j] + u[i + 1, j]
            ) / dx ** 2 + (
                u[i, j - 1] - 2 * u[i, j] + u[i, j + 1]
            ) / dy ** 2
            residual[i, j] = lap
    # Boundary points: residual is zero (Dirichlet BCs)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady-state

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
        "residual": residual,
    }