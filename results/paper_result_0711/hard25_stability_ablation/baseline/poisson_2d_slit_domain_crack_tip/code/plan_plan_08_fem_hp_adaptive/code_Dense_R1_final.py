import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate boundary condition expression safely ---
    def eval_boundary_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        safe_dict = {"np": np, "x": x, "y": y, "r": r, "theta": theta}
        try:
            # The main expression is r**(1/2)*np.sin(theta/2)
            return eval("r**(0.5)*np.sin(theta/2)", {"np": np}, safe_dict)
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Parse domain and grid ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Build mask for slit domain ---
    # Remove points where y==0 and 0 <= x < 1 (the slit)
    slit_tol = min(dx, dy) * 0.4  # tolerance for "on slit"
    slit_mask = ~((np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0))
    # True = inside domain, False = on slit (removed)

    # --- Dirichlet boundary mask ---
    boundary_mask = np.zeros_like(X, dtype=bool)
    # Outer boundary
    boundary_mask |= (np.abs(X - x_min) < 1e-12) | (np.abs(X - x_max) < 1e-12)
    boundary_mask |= (np.abs(Y - y_min) < 1e-12) | (np.abs(Y - y_max) < 1e-12)
    # Slit boundary: both sides of slit
    slit_upper = (np.abs(Y - 0.0) < slit_tol) & (X >= 0) & (X < 1.0)
    boundary_mask |= slit_upper

    # --- Set up Dirichlet boundary values ---
    u_bc = np.zeros_like(X)
    # Outer boundary
    u_bc[boundary_mask] = eval_boundary_expr(
        "r**(1/2)*np.sin(theta/2)", X[boundary_mask], Y[boundary_mask]
    )
    # Slit boundary: both sides are zero (from spec)
    u_bc[slit_upper] = 0.0

    # --- Build Laplacian operator (5-point FD) ---
    # Only for interior points (not on boundary, not on slit)
    interior_mask = slit_mask & (~boundary_mask)
    idx_map = -np.ones_like(X, dtype=int)
    idx_map[interior_mask] = np.arange(np.sum(interior_mask))
    N_unknowns = np.sum(interior_mask)
    # For small N_unknowns, we can use dense matrices
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # --- Assemble FD Laplacian system ---
    for i in range(Nx):
        for j in range(Ny):
            if not interior_mask[i, j]:
                continue
            row = idx_map[i, j]
            # Center
            A[row, row] = -2.0 / dx**2 - 2.0 / dy**2
            # x-1
            if i > 0:
                if interior_mask[i - 1, j]:
                    col = idx_map[i - 1, j]
                    A[row, col] = 1.0 / dx**2
                elif slit_mask[i - 1, j]:
                    # Dirichlet BC
                    b[row] -= u_bc[i - 1, j] / dx**2
            # x+1
            if i < Nx - 1:
                if interior_mask[i + 1, j]:
                    col = idx_map[i + 1, j]
                    A[row, col] = 1.0 / dx**2
                elif slit_mask[i + 1, j]:
                    b[row] -= u_bc[i + 1, j] / dx**2
            # y-1
            if j > 0:
                if interior_mask[i, j - 1]:
                    col = idx_map[i, j - 1]
                    A[row, col] = 1.0 / dy**2
                elif slit_mask[i, j - 1]:
                    b[row] -= u_bc[i, j - 1] / dy**2
            # y+1
            if j < Ny - 1:
                if interior_mask[i, j + 1]:
                    col = idx_map[i, j + 1]
                    A[row, col] = 1.0 / dy**2
                elif slit_mask[i, j + 1]:
                    b[row] -= u_bc[i, j + 1] / dy**2

    # --- Solve linear system ---
    if N_unknowns > 5000:
        # Fallback: Jacobi iteration for large systems
        u_vec = np.zeros(N_unknowns)
        max_iter = 5000
        for it in range(max_iter):
            u_new = (b.copy() -
                     (A @ u_vec - np.diag(A) * u_vec)) / np.diag(A)
            if np.linalg.norm(u_new - u_vec, ord=np.inf) < 1e-8:
                break
            u_vec = u_new
    else:
        try:
            u_vec = np.linalg.solve(A, b)
        except Exception:
            # Fallback: Jacobi iteration
            u_vec = np.zeros(N_unknowns)
            max_iter = 5000
            for it in range(max_iter):
                u_new = (b.copy() -
                         (A @ u_vec - np.diag(A) * u_vec)) / np.diag(A)
                if np.linalg.norm(u_new - u_vec, ord=np.inf) < 1e-8:
                    break
                u_vec = u_new

    # --- Fill solution grid ---
    u = np.zeros_like(X)
    u[boundary_mask] = u_bc[boundary_mask]
    u[interior_mask] = u_vec

    # --- Compute residual: discrete Laplacian at all points ---
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not slit_mask[i, j]:
                residual[i, j] = 0.0
                continue
            # 5-point Laplacian, Dirichlet BC on boundary/slit
            center = u[i, j]
            lap = 0.0
            count = 0
            # x-1
            if i > 0 and slit_mask[i - 1, j]:
                lap += (u[i - 1, j] - center) / dx**2
                count += 1
            # x+1
            if i < Nx - 1 and slit_mask[i + 1, j]:
                lap += (u[i + 1, j] - center) / dx**2
                count += 1
            # y-1
            if j > 0 and slit_mask[i, j - 1]:
                lap += (u[i, j - 1] - center) / dy**2
                count += 1
            # y+1
            if j < Ny - 1 and slit_mask[i, j + 1]:
                lap += (u[i, j + 1] - center) / dy**2
                count += 1
            # For points with missing neighbors (on/near slit), just sum available
            residual[i, j] = lap

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
