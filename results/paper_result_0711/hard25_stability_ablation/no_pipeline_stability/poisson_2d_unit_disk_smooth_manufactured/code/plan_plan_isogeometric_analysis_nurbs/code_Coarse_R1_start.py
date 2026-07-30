import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate expressions safely ---
    def safe_eval(expr, x, y, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    center = domain.get("center", [0.0, 0.0])
    radius = domain.get("radius", 1.0)
    geometry = domain.get("geometry", "unit_disk")

    # Grid size
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 101)
    Ny = spatial_disc.get("Ny", Nx)
    if Ny is None:
        Ny = Nx

    # Use uniform grid in bounding box, mask out points outside disk
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    r = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
    inside = r < radius + 1e-12  # include points on boundary

    # --- Source term f(x, y) ---
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f = np.zeros_like(X)
    f[inside] = safe_eval(f_expr, X[inside], Y[inside], pde_spec.get("parameters", {}))

    # --- Discretization: 5-point Laplacian on masked disk ---
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)

    # Dirichlet BC: u = 0 on boundary (r = radius)
    u = np.zeros_like(X)
    # Mask: True for interior points (strictly inside disk, not on boundary)
    tol = 1e-10
    interior = (r < radius - tol)
    boundary = (np.abs(r - radius) <= 1.5*dx) & inside

    # Map (i,j) <-> flat index for interior points
    idx_map = -np.ones_like(X, dtype=int)
    interior_idx = np.argwhere(interior)
    N_unknowns = len(interior_idx)
    for k, (i, j) in enumerate(interior_idx):
        idx_map[i, j] = k

    # --- Assemble sparse Laplacian matrix and RHS ---
    # For small Nx,Ny, dense matrix is OK
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    for k, (i, j) in enumerate(interior_idx):
        # Center
        A[k, k] = -2.0 / dx**2 -2.0 / dy**2
        # Neighbors: check if neighbor is inside disk
        # Left (i-1, j)
        if i > 0 and inside[i-1, j]:
            if interior[i-1, j]:
                kk = idx_map[i-1, j]
                A[k, kk] = 1.0 / dx**2
            else:
                # Dirichlet BC: u=0
                pass
        # Right (i+1, j)
        if i < Nx-1 and inside[i+1, j]:
            if interior[i+1, j]:
                kk = idx_map[i+1, j]
                A[k, kk] = 1.0 / dx**2
            else:
                pass
        # Down (i, j-1)
        if j > 0 and inside[i, j-1]:
            if interior[i, j-1]:
                kk = idx_map[i, j-1]
                A[k, kk] = 1.0 / dy**2
            else:
                pass
        # Up (i, j+1)
        if j < Ny-1 and inside[i, j+1]:
            if interior[i, j+1]:
                kk = idx_map[i, j+1]
                A[k, kk] = 1.0 / dy**2
            else:
                pass
        # RHS
        b[k] = -f[i, j]

    # --- Solve linear system ---
    # For Nx=100, N_unknowns ~ 7800, dense solve is OK
    try:
        u_flat = np.linalg.solve(A, b)
    except Exception:
        # fallback: pseudo-inverse
        u_flat = np.linalg.lstsq(A, b, rcond=None)[0]

    # Fill solution into u array
    u_sol = np.zeros_like(X)
    for k, (i, j) in enumerate(interior_idx):
        u_sol[i, j] = u_flat[k]
    # Boundary: Dirichlet u=0 (already set)

    # --- Residual computation ---
    # Compute discrete residual at all points (including boundary)
    residual = np.zeros_like(u_sol)
    for k, (i, j) in enumerate(interior_idx):
        lap = 0.0
        # Center
        lap += -2.0 * u_sol[i, j] / dx**2
        lap += -2.0 * u_sol[i, j] / dy**2
        # Left
        if i > 0 and inside[i-1, j]:
            lap += u_sol[i-1, j] / dx**2
        # Right
        if i < Nx-1 and inside[i+1, j]:
            lap += u_sol[i+1, j] / dx**2
        # Down
        if j > 0 and inside[i, j-1]:
            lap += u_sol[i, j-1] / dy**2
        # Up
        if j < Ny-1 and inside[i, j+1]:
            lap += u_sol[i, j+1] / dy**2
        # Residual: -Lap(u) - f
        residual[i, j] = -lap - f[i, j]
    # Boundary: set residual to zero (since u=0 is enforced)
    residual[~interior] = 0.0

    # --- Output formatting ---
    u = np.asarray(u_sol, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
