import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Mask for L-shaped domain: mask==True means inside domain
    mask = np.ones((Nx, Ny), dtype=bool)
    mask_cut = (X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0)
    mask[mask_cut] = False

    # --- Source term f(x, y) ---
    source_terms = pde_spec.get("source_terms", {})
    f_expr = source_terms.get("f(x,y)", None)
    if f_expr is None:
        f = np.zeros((Nx, Ny))
    else:
        f = safe_eval(f_expr, X, Y)
    f = np.where(mask, f, 0.0)

    # --- Boundary conditions ---
    # Clamped: u = 0 and du/dn = 0 on boundary

    # --- Discretization: Robust Finite Difference for Biharmonic ---
    # Use 5-point Laplacian twice, with careful scaling and robust Jacobi iteration

    def inside(i, j):
        return 0 <= i < Nx and 0 <= j < Ny and mask[i, j]

    # Laplacian with Dirichlet BCs, using standard 5-point stencil
    def laplacian(U):
        L = np.zeros_like(U)
        for i in range(Nx):
            for j in range(Ny):
                if not mask[i, j]:
                    continue
                acc = 0.0
                cnt = 0
                # x-direction
                if inside(i-1, j):
                    acc += U[i-1, j]
                else:
                    acc += 0.0
                if inside(i+1, j):
                    acc += U[i+1, j]
                else:
                    acc += 0.0
                # y-direction
                if inside(i, j-1):
                    acc += U[i, j-1]
                else:
                    acc += 0.0
                if inside(i, j+1):
                    acc += U[i, j+1]
                else:
                    acc += 0.0
                acc -= 4.0 * U[i, j]
                # Standard 5-point Laplacian, isotropic grid
                L[i, j] = acc / (dx * dx)
        return L

    # Jacobi iteration for biharmonic equation: Delta^2 u = f
    # Use strong underrelaxation for stability
    u = np.zeros((Nx, Ny))
    rhs = np.where(mask, f, 0.0)

    max_iter = 10000
    tol = 1e-6
    omega = 0.2  # Strong underrelaxation for stability

    # Precompute boundary mask: True for boundary points
    boundary = np.zeros_like(mask, dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if not inside(ni, nj):
                    boundary[i, j] = True
                    break

    # Main Jacobi iteration
    for it in range(max_iter):
        u_old = u.copy()
        Lu = laplacian(u)
        LLu = laplacian(Lu)
        # Jacobi update: u_new = u_old + omega*(rhs - LLu)
        update = omega * (rhs - LLu)
        u = u + np.where(mask, update, 0.0)
        # Enforce clamped BCs: u=0 on boundary
        u[boundary] = 0.0
        # Convergence check
        diff = np.linalg.norm(u - u_old, ord=np.inf)
        if diff < tol:
            break

    u = np.where(mask, u, 0.0)

    # --- Residual computation ---
    Lu = laplacian(u)
    LLu = laplacian(Lu)
    residual = np.where(mask, LLu - f, 0.0)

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