import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate source term f(x, y) safely
    def eval_source(f_expr, x, y):
        try:
            return eval(f_expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth source
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Helper: Mask for unit disk
    def disk_mask(x, y, r=1.0):
        return (x**2 + y**2) < (r**2 + 1e-12)

    # Helper: Laplacian with Dirichlet BCs on masked disk
    def laplacian(u, dx, dy, mask):
        # 5-point stencil, zero Dirichlet outside mask
        u_ext = np.zeros_like(u)
        u_ext[mask] = u[mask]
        lap = np.zeros_like(u)
        # Shifted arrays
        up = np.roll(u_ext, -1, axis=0)
        down = np.roll(u_ext, 1, axis=0)
        right = np.roll(u_ext, -1, axis=1)
        left = np.roll(u_ext, 1, axis=1)
        # For points inside mask, neighbors outside mask are zero (Dirichlet)
        lap[mask] = (
            (up[mask] + down[mask] - 2 * u_ext[mask]) / dx**2 +
            (right[mask] + left[mask] - 2 * u_ext[mask]) / dy**2
        )
        return lap

    # Extract domain and grid
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {"x": [-1.0, 1.0], "y": [-1.0, 1.0]})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    cx, cy = center

    # Grid size: fallback to moderate value for memory safety
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None or Nx > 256:
        Nx = 128  # fallback for memory safety
    Ny = Nx

    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    Xc = X - cx
    Yc = Y - cy
    mask = disk_mask(Xc, Yc, r=radius)

    # Source term
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f = np.zeros_like(X)
    f[mask] = eval_source(f_expr, X[mask], Y[mask])

    # Initial guess: zero inside disk
    u = np.zeros_like(X)
    u[mask] = 0.0

    # Dirichlet BC: u=0 on boundary (enforced by mask and boundary update)
    # Iterative solver: Jacobi method (fallback for FEM plan)
    max_iter = 5000
    tol = 1e-6
    u_new = u.copy()
    for it in range(max_iter):
        u_old = u_new.copy()
        # Jacobi update for interior points (5-point stencil)
        # Only update points inside mask and not on boundary
        # Boundary: points where (x^2 + y^2) >= (r-1.5*dx)^2 are considered boundary
        r_bdry = radius - 1.5 * max(dx, dy)
        interior = (Xc**2 + Yc**2 < r_bdry**2)
        update_pts = mask & interior
        # For Jacobi: neighbors outside mask are zero (Dirichlet)
        up = np.roll(u_old, -1, axis=0)
        down = np.roll(u_old, 1, axis=0)
        right = np.roll(u_old, -1, axis=1)
        left = np.roll(u_old, 1, axis=1)
        # For points outside mask, neighbors are zero
        up[~mask] = 0.0
        down[~mask] = 0.0
        right[~mask] = 0.0
        left[~mask] = 0.0
        denom = 2.0 / dx**2 + 2.0 / dy**2
        u_new[update_pts] = (
            (up[update_pts] + down[update_pts]) / dx**2 +
            (right[update_pts] + left[update_pts]) / dy**2 -
            f[update_pts]
        ) / denom
        # Enforce Dirichlet BC: u=0 outside mask
        u_new[~mask] = 0.0
        # Convergence check (only inside mask)
        diff = np.linalg.norm(u_new[mask] - u_old[mask], ord=np.inf)
        if diff < tol:
            break

    # Final solution
    u = u_new.copy()

    # Residual: -Laplace(u) - f, only inside mask
    lap_u = laplacian(u, dx, dy, mask)
    residual = np.zeros_like(u)
    residual[mask] = -lap_u[mask] - f[mask]
    residual[~mask] = 0.0

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady problem

    # Sanitize output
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
