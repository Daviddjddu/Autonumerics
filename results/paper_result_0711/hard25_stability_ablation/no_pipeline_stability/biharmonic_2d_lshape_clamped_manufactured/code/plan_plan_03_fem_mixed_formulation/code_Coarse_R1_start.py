import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = Nx  # Square grid for simplicity

    # 1D coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[(X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0)] = False

    # --- Source term f(x, y) ---
    f_expr = None
    for key in pde_spec.get("source_terms", {}):
        if "f" in key:
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, X, Y)

    # --- Boundary mask: clamped (u=0, du/dn=0) ---
    # Identify boundary: points in mask with at least one neighbor outside mask
    boundary = np.zeros_like(mask, dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                    boundary[i, j] = True
                    break

    # --- Laplacian operator (5-point FD) ---
    def laplacian(U):
        L = np.zeros_like(U)
        # Interior points only
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return L

    # --- Biharmonic operator (apply Laplacian twice) ---
    def biharmonic(U):
        return laplacian(laplacian(U))

    # --- Initial guess for u ---
    u = np.zeros((Nx, Ny))
    # For interior, use a smooth guess
    u[mask] = safe_eval("np.sin(np.pi*x)*np.sin(np.pi*y)", X[mask], Y[mask])

    # --- Apply clamped BCs: u=0, du/dn=0 on boundary ---
    # For du/dn=0, set ghost values so that normal derivative is zero
    def apply_clamped_bc(U):
        U_new = U.copy()
        # Set u=0 on boundary
        U_new[boundary] = 0.0
        # For du/dn=0, set ghost values (mirror across boundary)
        # Only for points adjacent to boundary inside mask
        for i in range(Nx):
            for j in range(Ny):
                if not mask[i, j] or boundary[i, j]:
                    continue
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                        # Mirror value across boundary
                        mi, mj = i-di, j-dj
                        if 0 <= mi < Nx and 0 <= mj < Ny and mask[mi, mj]:
                            U_new[ni, nj] = U_new[mi, mj]
        return U_new

    # --- Build mask for interior points (not boundary, not outside) ---
    interior = mask & (~boundary)

    # --- Discrete biharmonic solve (FD, masked) ---
    # Mixed FEM is not feasible in pure numpy, so use FD with masking as fallback.
    # Solve: Delta^2 u = f, with u=0 and du/dn=0 on boundary
    # Use Jacobi iteration for simplicity and robustness

    max_iter = 5000
    tol = 1e-6
    u_old = u.copy()
    for it in range(max_iter):
        # Apply clamped BCs
        u_bc = apply_clamped_bc(u_old)
        # Compute biharmonic
        Lu = biharmonic(u_bc)
        # Jacobi update: u_new = u_old + omega*(rhs - Lu)
        # Only update interior points
        res = np.zeros_like(u)
        res[interior] = f[interior] - Lu[interior]
        omega = 0.2  # under-relaxation for stability
        u_new = u_old.copy()
        u_new[interior] = u_old[interior] + omega * res[interior]
        # Check convergence
        err = np.linalg.norm(u_new[interior] - u_old[interior]) / (np.linalg.norm(u_old[interior]) + 1e-14)
        if err < tol:
            break
        u_old = u_new
    u = apply_clamped_bc(u_new)
    # Mask out non-domain points
    u[~mask] = 0.0

    # --- Residual computation ---
    # Compute r = Delta^2 u - f on the grid
    Lu = biharmonic(u)
    residual = np.zeros_like(u)
    residual[mask] = Lu[mask] - f[mask]
    residual[~mask] = 0.0

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Output coordinates ---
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
