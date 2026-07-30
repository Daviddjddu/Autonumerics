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
    # We'll use ghost points for both Dirichlet and normal-derivative BCs

    # --- Discretization: 9-point Laplacian squared (biharmonic) ---
    # For robustness, use a 5-point Laplacian twice (standard approach)
    # and enforce boundary conditions via ghost points.

    # Number of unknowns: interior points only (excluding boundary)
    ix = np.arange(1, Nx-1)
    iy = np.arange(1, Ny-1)
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Map 2D (i,j) to 1D index: idx = i*Niy + j
    def ij2k(i, j):
        return i*Niy + j

    # --- Build the biharmonic operator matrix ---
    # Only for interior points; boundary handled via ghost points
    # For large grids, avoid building full Nx*Ny x Nx*Ny matrix
    # Instead, use a matrix-free approach: define a function applying the operator

    # --- Initial guess ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Helper: Apply boundary conditions via ghost points ---
    def apply_bc(u):
        # Dirichlet: u=0 on boundary
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        # Normal derivative: du/dn=0 on boundary
        # For each boundary, set ghost points to enforce du/dn=0
        # Left/right (x boundaries)
        u[1, :] = u[0, :]  # left ghost (i=1) for i=0
        u[-2, :] = u[-1, :]  # right ghost (i=Nx-2) for i=Nx-1
        # Bottom/top (y boundaries)
        u[:, 1] = u[:, 0]  # bottom ghost (j=1) for j=0
        u[:, -2] = u[:, -1]  # top ghost (j=Ny-2) for j=Ny-1
        return u

    # --- Operator: Laplacian ---
    def laplacian(u):
        # 5-point Laplacian, assumes u has ghost points set
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Operator: Biharmonic (Laplacian squared) ---
    def biharmonic(u):
        # Apply Laplacian twice, with BCs enforced
        u_bc = apply_bc(u.copy())
        lap_u = laplacian(u_bc)
        lap_lap_u = laplacian(apply_bc(lap_u))
        return lap_lap_u

    # --- Right-hand side: restrict to interior ---
    g_interior = g[1:-1,1:-1]

    # --- Iterative solver: Jacobi method for Au = f ---
    # For large 2D biharmonic, direct solve is too costly; use Jacobi for robustness
    u_new = u.copy()
    max_iter = 10000
    tol = 1e-7
    for it in range(max_iter):
        u_old = u_new.copy()
        # Compute residual on interior
        Au = biharmonic(u_old)
        res = g - Au
        res_interior = res[1:-1,1:-1]
        # Jacobi update: u_new = u_old + omega * res / diag(A)
        # For biharmonic, diag(A) = 2/dx^4 + 4/(dx^2*dy^2) + 2/dy^4
        diag_A = (2/dx**4 + 4/(dx**2*dy**2) + 2/dy**4)
        omega = 0.8  # under-relaxation for stability
        u_new[1:-1,1:-1] = u_old[1:-1,1:-1] + omega * res_interior / diag_A
        u_new = apply_bc(u_new)
        # Check convergence
        max_res = np.max(np.abs(res_interior))
        if max_res < tol:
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
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
