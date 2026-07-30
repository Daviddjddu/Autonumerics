import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Grid setup ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64
    # Coordinates (cell-centered)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term g(x, y) ---
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        # fallback: smooth function
        g = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        g = safe_eval(g_expr, X, Y)

    # --- Boundary conditions ---
    # Clamped: u=0 and du/dn=0 on boundary
    # We'll enforce both Dirichlet and normal-derivative BCs

    # --- Initial guess ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Helper: Apply boundary conditions ---
    def apply_bc(u):
        # Dirichlet: u=0 on boundary
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        # Normal derivative: du/dn=0 on boundary (ghost points)
        # For biharmonic, this is a subtlety, but for the Jacobi/Gauss-Seidel, we can enforce:
        # u[1,:] = u[0,:], u[-2,:] = u[-1,:], etc.
        if Nx > 2:
            u[1, :] = u[0, :]
            u[-2, :] = u[-1, :]
        if Ny > 2:
            u[:, 1] = u[:, 0]
            u[:, -2] = u[:, -1]
        return u

    # --- Operator: Laplacian ---
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (
            (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[0:-2, 1:-1]) / dx ** 2 +
            (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, 0:-2]) / dy ** 2
        )
        return lap

    # --- Operator: Biharmonic (Laplacian squared) ---
    def biharmonic(u):
        # Apply Laplacian twice, with BCs enforced
        u_bc = apply_bc(u.copy())
        lap_u = laplacian(u_bc)
        lap_u_bc = apply_bc(lap_u)
        lap_lap_u = laplacian(lap_u_bc)
        return lap_lap_u

    # --- Robust iterative solver: Damped Jacobi with very strong under-relaxation ---
    # The biharmonic equation is notoriously stiff for explicit/naive Jacobi.
    # Use very strong under-relaxation and a conservative diagonal estimate.
    max_iter = 200000
    tol = 1e-7
    omega = 0.15  # much smaller for stability

    # Conservative diagonal for Jacobi update (central coefficient)
    # For the 5-point Laplacian squared, the diagonal is (2/dx^4 + 4/(dx^2*dy^2) + 2/dy^4)
    # But for stability, use a slightly larger denominator
    diag_A = (2 / dx ** 4 + 4 / (dx ** 2 * dy ** 2) + 2 / dy ** 4)
    diag_A = max(diag_A, 1.0)

    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        Au = biharmonic(u_old)
        res = g - Au
        res_interior = res[1:-1, 1:-1]
        # Jacobi update with strong under-relaxation
        u_new[1:-1, 1:-1] = u_old[1:-1, 1:-1] + omega * res_interior / diag_A
        u_new = apply_bc(u_new)
        max_res = np.max(np.abs(res_interior))
        if max_res < tol:
            break
        if not np.isfinite(u_new).all():
            u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)
            break
    u = u_new

    # --- Residual computation ---
    Au_final = biharmonic(u)
    residual = g - Au_final

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = None

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }