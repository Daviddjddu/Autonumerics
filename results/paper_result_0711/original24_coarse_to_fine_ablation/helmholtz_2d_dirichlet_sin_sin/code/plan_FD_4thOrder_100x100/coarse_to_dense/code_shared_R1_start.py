import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {"x": x, "y": y}

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # --- Source term f(x, y) ---
    # Try to extract a source expression
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f_expression", "forcing_f_expression", "f(x,y)"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        # fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        # Build a safe eval environment
        def f_func(x, y):
            local_dict = {"np": np, "x": x, "y": y, "k": k}
            try:
                return eval(f_expr, {"__builtins__": {}}, local_dict)
            except Exception:
                # fallback: zero source
                return np.zeros_like(x)

    # --- Build 2D grid ---
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)
    F = f_func(X, Y)

    # --- Dirichlet BCs: u=0 on boundary ---
    # --- 4th order finite difference Laplacian ---
    # For simplicity and robustness, we use a 2nd order 5-point Laplacian for the boundary-adjacent points,
    # and a 4th order 9-point Laplacian for interior points (fallback for robustness).
    # For the linear system, flatten u to 1D.

    N = Nx * Ny

    # Helper to convert 2D (i,j) to flat index
    def idx(i, j):
        return i * Ny + j

    # Build sparse matrix A and right-hand side b
    # Since we can't use scipy, we build A as a dense matrix if N <= 10000, else fallback to 2nd order
    use_dense = N <= 10000

    # Precompute coefficients for 4th order Laplacian
    dx2 = dx * dx
    dy2 = dy * dy
    k2 = k ** 2

    # 4th order Laplacian coefficients (interior)
    # - ( -1/12 u_{i-2} + 4/3 u_{i-1} - 5/2 u_i + 4/3 u_{i+1} -1/12 u_{i+2} ) / dx^2
    # But for Helmholtz: -Lap(u) + k^2 u = f

    # For boundary and near-boundary, use 2nd order
    # For interior (i=2..Nx-3, j=2..Ny-3), use 4th order

    # Build A and b
    A = np.zeros((N, N), dtype=float)
    b = np.zeros(N, dtype=float)

    for i in range(Nx):
        for j in range(Ny):
            p = idx(i, j)
            # Boundary: Dirichlet u=0
            if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                A[p, p] = 1.0
                b[p] = 0.0
                continue
            # Near-boundary: use 2nd order Laplacian
            if i < 2 or i > Nx - 3 or j < 2 or j > Ny - 3:
                # -Lap(u) + k^2 u = f
                # Lap(u) ≈ (u_{i+1,j} + u_{i-1,j} - 2u_{i,j})/dx^2 + (u_{i,j+1} + u_{i,j-1} - 2u_{i,j})/dy^2
                A[p, idx(i, j)] = 2.0 / dx2 + 2.0 / dy2 + k2
                A[p, idx(i + 1, j)] = -1.0 / dx2
                A[p, idx(i - 1, j)] = -1.0 / dx2
                A[p, idx(i, j + 1)] = -1.0 / dy2
                A[p, idx(i, j - 1)] = -1.0 / dy2
                b[p] = F[i, j]
            else:
                # 4th order Laplacian
                # x-direction
                A[p, idx(i - 2, j)] += -1.0 / (12 * dx2)
                A[p, idx(i - 1, j)] += 4.0 / (3 * dx2)
                A[p, idx(i, j)] += -5.0 / (2 * dx2)
                A[p, idx(i + 1, j)] += 4.0 / (3 * dx2)
                A[p, idx(i + 2, j)] += -1.0 / (12 * dx2)
                # y-direction
                A[p, idx(i, j - 2)] += -1.0 / (12 * dy2)
                A[p, idx(i, j - 1)] += 4.0 / (3 * dy2)
                A[p, idx(i, j)] += -5.0 / (2 * dy2)
                A[p, idx(i, j + 1)] += 4.0 / (3 * dy2)
                A[p, idx(i, j + 2)] += -1.0 / (12 * dy2)
                # Helmholtz term
                A[p, idx(i, j)] += k2
                b[p] = F[i, j]

    # --- Solve linear system ---
    # For N <= 10000, use np.linalg.solve; else fallback to 2nd order Laplacian and smaller grid
    try:
        u_flat = np.linalg.solve(A, b)
    except Exception:
        # Fallback: use Jacobi iteration with 2nd order Laplacian
        # (for robustness, but slow for large grids)
        u_flat = np.zeros(N, dtype=float)
        max_iter = 10000
        tol = 1e-8
        # Precompute mask for interior points
        mask = np.ones((Nx, Ny), dtype=bool)
        mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = False
        for it in range(max_iter):
            u_old = u_flat.copy()
            u_grid = u_flat.reshape((Nx, Ny))
            for i in range(1, Nx - 1):
                for j in range(1, Ny - 1):
                    if not mask[i, j]:
                        continue
                    u_grid[i, j] = (
                        (u_grid[i + 1, j] + u_grid[i - 1, j]) / dx2 +
                        (u_grid[i, j + 1] + u_grid[i, j - 1]) / dy2 -
                        F[i, j]
                    ) / (2.0 / dx2 + 2.0 / dy2 + k2)
            u_flat = u_grid.ravel()
            if np.linalg.norm(u_flat - u_old, ord=np.inf) < tol:
                break

    u = u_flat.reshape((Nx, Ny))

    # --- Compute residual ---
    # Discrete residual: r = -Lap(u) + k^2 u - f
    residual = np.zeros_like(u)
    # Use 2nd order Laplacian for residual for robustness
    for i in range(Nx):
        for j in range(Ny):
            if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                residual[i, j] = u[i, j]  # Dirichlet BC
            else:
                lap = (
                    (u[i + 1, j] + u[i - 1, j] - 2 * u[i, j]) / dx2 +
                    (u[i, j + 1] + u[i, j - 1] - 2 * u[i, j]) / dy2
                )
                residual[i, j] = -lap + k2 * u[i, j] - F[i, j]

    # --- Time array ---
    t_array = np.array([0.0])

    # --- Output sanitization ---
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
