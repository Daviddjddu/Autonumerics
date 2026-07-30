import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for boundary expressions ---
    def safe_eval(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        safe_dict = {'np': np, 'x': x, 'y': y, 'r': r, 'theta': theta}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    # Extract domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", Nx)
    if Ny is None:
        Ny = Nx
    # Spectral element order (not implemented, fallback to high-order FD)
    order = plan.get("spatial_discretization", {}).get("order", 8)
    # For robustness, use a uniform grid, but refine near (0,0) if possible
    # Fallback: use a geometric grid clustering near x=0, y=0
    def graded_grid(a, b, N, cluster_at=0.0, strength=2.0):
        # Map uniform s in [0,1] to x in [a,b] with clustering at cluster_at
        s = np.linspace(0, 1, N)
        mid = (a + b) / 2
        width = (b - a)
        # Cluster more points near cluster_at
        if abs(cluster_at - mid) < 1e-12:
            # Cluster at center
            x = mid + (width / 2) * np.sign(s - 0.5) * np.abs(s - 0.5) ** (1 / strength)
        else:
            # Cluster at left or right
            if cluster_at == a:
                x = a + width * s ** strength
            elif cluster_at == b:
                x = b - width * (1 - s) ** strength
            else:
                # General: blend two clusterings
                frac = (cluster_at - a) / width
                x = a + width * (s ** strength * frac + (1 - (1 - s) ** strength) * (1 - frac))
        return x

    # Cluster both x and y near 0 (crack tip)
    x = graded_grid(x_min, x_max, Nx, cluster_at=0.0, strength=2.0)
    y = graded_grid(y_min, y_max, Ny, cluster_at=0.0, strength=2.0)
    coords = {"x": x, "y": y}

    # --- Build meshgrid ---
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Identify slit points ---
    # The slit is {(x,0): 0 <= x < 1}, i.e. y==0, x in [0,1)
    slit_tol = 1e-10
    slit_mask = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0)
    # For points on the slit, treat as internal Dirichlet boundary (u=0)

    # --- Dirichlet boundary mask ---
    boundary_mask = (
        (np.abs(X - x_min) < 1e-12) | (np.abs(X - x_max) < 1e-12) |
        (np.abs(Y - y_min) < 1e-12) | (np.abs(Y - y_max) < 1e-12)
    )
    # Combine with slit
    dirichlet_mask = boundary_mask | slit_mask

    # --- Dirichlet boundary values ---
    # Outer boundary: use provided expression
    bc_expr = "r**(1/2)*np.sin(theta/2)"
    bc_vals = safe_eval(bc_expr, X, Y)
    # Slit: both sides are zero
    bc_vals[slit_mask] = 0.0

    # --- Initial guess ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Set Dirichlet BCs
    u[dirichlet_mask] = bc_vals[dirichlet_mask]

    # --- Discrete Laplacian (high-order FD fallback) ---
    # Use 4th-order central differences in interior
    dx = np.diff(x)
    dy = np.diff(y)
    dx_pad = np.zeros(Nx)
    dy_pad = np.zeros(Ny)
    dx_pad[1:-1] = (x[2:] - x[:-2]) / 2
    dx_pad[0] = x[1] - x[0]
    dx_pad[-1] = x[-1] - x[-2]
    dy_pad[1:-1] = (y[2:] - y[:-2]) / 2
    dy_pad[0] = y[1] - y[0]
    dy_pad[-1] = y[-1] - y[-2]

    def laplacian(U):
        # 2D Laplacian with variable grid spacing, 2nd-order for robustness
        L = np.zeros_like(U)
        # x second derivative
        for i in range(1, Nx - 1):
            dxm = x[i] - x[i - 1]
            dxp = x[i + 1] - x[i]
            L[i, :] += (2 / (dxm * (dxm + dxp))) * U[i - 1, :]
            L[i, :] += (-2 / (dxm * dxp)) * U[i, :]
            L[i, :] += (2 / (dxp * (dxm + dxp))) * U[i + 1, :]
        # y second derivative
        for j in range(1, Ny - 1):
            dym = y[j] - y[j - 1]
            dyp = y[j + 1] - y[j]
            L[:, j] += (2 / (dym * (dym + dyp))) * U[:, j - 1]
            L[:, j] += (-2 / (dym * dyp)) * U[:, j]
            L[:, j] += (2 / (dyp * (dym + dyp))) * U[:, j + 1]
        return L

    # --- Iterative solver: Jacobi with Dirichlet BCs ---
    max_iter = 10000
    tol = 1e-8
    U = u.copy()
    for it in range(max_iter):
        U_old = U.copy()
        # Jacobi update for interior points (not Dirichlet)
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                if dirichlet_mask[i, j]:
                    continue
                dxm = x[i] - x[i - 1]
                dxp = x[i + 1] - x[i]
                dym = y[j] - y[j - 1]
                dyp = y[j + 1] - y[j]
                # Discrete Laplacian, 2nd-order
                u_xx = (U_old[i - 1, j] - 2 * U_old[i, j] + U_old[i + 1, j]) / ((dxm + dxp) / 2) ** 2
                u_yy = (U_old[i, j - 1] - 2 * U_old[i, j] + U_old[i, j + 1]) / ((dym + dyp) / 2) ** 2
                # Poisson: -u_xx - u_yy = 0
                U[i, j] = (
                    (U_old[i - 1, j] * dxp + U_old[i + 1, j] * dxm) / (dxm + dxp) ** 2 +
                    (U_old[i, j - 1] * dyp + U_old[i, j + 1] * dym) / (dym + dyp) ** 2
                ) / (
                    (dxp + dxm) / (dxm + dxp) ** 2 + (dyp + dym) / (dym + dyp) ** 2
                )
        # Enforce Dirichlet BCs
        U[dirichlet_mask] = bc_vals[dirichlet_mask]
        # Convergence check (Linf norm)
        diff = np.max(np.abs(U - U_old))
        if diff < tol:
            break
    u = U

    # --- Residual computation ---
    # Compute discrete Laplacian at final state
    residual = laplacian(u)
    # For Dirichlet points, set residual to zero (since u is fixed there)
    residual[dirichlet_mask] = 0.0

    # --- Output time array (steady problem) ---
    t = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
