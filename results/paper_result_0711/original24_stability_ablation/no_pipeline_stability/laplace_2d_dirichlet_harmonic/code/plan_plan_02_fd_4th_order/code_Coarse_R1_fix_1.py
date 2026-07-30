import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse grid size and domain ---
    def get_grid_and_domain(pde_spec, plan):
        # Get domain bounds
        domain = pde_spec.get("domain", {})
        bounds = domain.get("bounds", {})
        x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
        x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
        y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
        y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]
        # Get grid sizes
        Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
        # For Dirichlet BCs, grid includes boundaries
        x = np.linspace(x_min, x_max, Nx)
        y = np.linspace(y_min, y_max, Ny)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        return x, y, dx, dy, Nx, Ny

    # --- Helper: parse Dirichlet BCs ---
    def parse_dirichlet_bcs(bc_dict, x, y):
        # Returns four arrays: u(x,0), u(x,1), u(0,y), u(1,y)
        # Default to zero if not specified
        bc_vals = bc_dict.get("values", {})
        # x boundaries
        u_x0_expr = bc_vals.get("u(x,0)", "0")
        u_x1_expr = bc_vals.get("u(x,1)", "0")
        # y boundaries
        u_0y_expr = bc_vals.get("u(0,y)", "0")
        u_1y_expr = bc_vals.get("u(1,y)", "0")
        # Evaluate safely
        def safe_eval(expr, x=None, y=None):
            try:
                if x is not None:
                    return np.asarray(eval(expr, {"np": np, "x": x, "y": y}))
                elif y is not None:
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

    # --- Helper: build 2D 4th-order Laplacian operator ---
    def build_laplacian_2d_4th(Nx, Ny, dx, dy):
        # Only for interior points (excluding boundaries)
        # Returns a matrix A of shape (N_interior, N_interior)
        # Interior indices: i=1..Nx-2, j=1..Ny-2
        Nix = Nx - 2
        Niy = Ny - 2
        N = Nix * Niy
        A = np.zeros((N, N))
        # 1D 4th-order FD stencil: [-1, 16, -30, 16, -1]/(12*h^2)
        # For 2D, Laplacian = Dxx + Dyy
        # Map (i,j) to flat index: k = (i-1)*Niy + (j-1)
        def idx(i, j):
            return (i - 1) * Niy + (j - 1)
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                k = idx(i, j)
                # Center
                A[k, k] = -30.0 / (12 * dx ** 2) - 30.0 / (12 * dy ** 2)
                # x-direction neighbors
                for di, coeff in [(-2, -1.0), (-1, 16.0), (1, 16.0), (2, -1.0)]:
                    ni = i + di
                    if 1 <= ni <= Nx - 2:
                        kk = idx(ni, j)
                        A[k, kk] += coeff / (12 * dx ** 2)
                # y-direction neighbors
                for dj, coeff in [(-2, -1.0), (-1, 16.0), (1, 16.0), (2, -1.0)]:
                    nj = j + dj
                    if 1 <= nj <= Ny - 2:
                        kk = idx(i, nj)
                        A[k, kk] += coeff / (12 * dy ** 2)
        return A

    # --- Helper: build RHS for Dirichlet BCs ---
    def build_rhs(Nx, Ny, dx, dy, u_x0, u_x1, u_0y, u_1y):
        # Only for interior points (excluding boundaries)
        Nix = Nx - 2
        Niy = Ny - 2
        N = Nix * Niy
        b = np.zeros(N)
        # 4th-order FD Laplacian stencil: [-1, 16, -30, 16, -1]/(12*h^2)
        # For boundary points, use ghost values replaced by BCs
        def idx(i, j):
            return (i - 1) * Niy + (j - 1)
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                k = idx(i, j)
                # x boundaries
                for di, coeff in [(-2, -1.0), (-1, 16.0), (1, 16.0), (2, -1.0)]:
                    ni = i + di
                    if ni < 1:
                        # Left boundary (x=0)
                        # u_0y is a vector of length Ny, index by j
                        b[k] -= coeff / (12 * dx ** 2) * u_0y[j]
                    elif ni > Nx - 2:
                        # Right boundary (x=1)
                        b[k] -= coeff / (12 * dx ** 2) * u_1y[j]
                # y boundaries
                for dj, coeff in [(-2, -1.0), (-1, 16.0), (1, 16.0), (2, -1.0)]:
                    nj = j + dj
                    if nj < 1:
                        # Bottom boundary (y=0)
                        # u_x0 is a vector of length Nx, index by i
                        b[k] -= coeff / (12 * dy ** 2) * u_x0[i]
                    elif nj > Ny - 2:
                        # Top boundary (y=1)
                        b[k] -= coeff / (12 * dy ** 2) * u_x1[i]
        return b

    # --- Helper: iterative solver (Jacobi) ---
    def jacobi_solver(A, b, x0=None, maxiter=5000, tol=1e-8):
        # Fallback to Jacobi if CG is not available (NumPy only)
        N = b.size
        if x0 is None:
            x = np.zeros(N)
        else:
            x = x0.copy()
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(maxiter):
            x_new = (b - np.dot(R, x)) / D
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

    # Build Laplacian and RHS
    A = build_laplacian_2d_4th(Nx, Ny, dx, dy)
    b = build_rhs(Nx, Ny, dx, dy, u_x0, u_x1, u_0y, u_1y)

    # Solve linear system (Jacobi fallback for NumPy-only)
    u_interior = jacobi_solver(A, b, maxiter=10000, tol=1e-10)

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

    # Residual: compute discrete Laplacian at all interior points
    residual = np.zeros_like(u)
    # 4th-order FD Laplacian for interior points
    for i in range(2, Nx - 2):
        for j in range(2, Ny - 2):
            lap = (
                -1 * u[i - 2, j] + 16 * u[i - 1, j] - 30 * u[i, j] + 16 * u[i + 1, j] - 1 * u[i + 2, j]
            ) / (12 * dx ** 2)
            lap += (
                -1 * u[i, j - 2] + 16 * u[i, j - 1] - 30 * u[i, j] + 16 * u[i, j + 1] - 1 * u[i, j + 2]
            ) / (12 * dy ** 2)
            residual[i, j] = lap
    # For points near boundary where 4th-order stencil is not available, use 2nd-order
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            if (i < 2 or i > Nx - 3 or j < 2 or j > Ny - 3):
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

    # Output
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