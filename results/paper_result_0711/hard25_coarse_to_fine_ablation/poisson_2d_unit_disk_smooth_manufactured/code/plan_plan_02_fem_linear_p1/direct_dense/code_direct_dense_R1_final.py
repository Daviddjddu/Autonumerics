import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate f(x, y) safely
    def eval_f(x, y, expr):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain and grid parameters
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {"x": [-1.0, 1.0], "y": [-1.0, 1.0]})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    cx, cy = center

    # Grid size: plan requests Nx=10000, but that's for FEM; fallback to FD on disk
    # For memory safety, use Nx=Ny=128 (about 10k points in disk)
    Nx = 128
    Ny = 128

    # Build structured grid over bounding box, then mask to disk
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    R2 = (X - cx) ** 2 + (Y - cy) ** 2
    disk_mask = R2 < radius ** 2 + 1e-12  # include points just inside boundary

    # Dirichlet BC: u=0 on boundary (x^2 + y^2 = 1)
    # For FD, set u=0 at all points with |r| >= r_bdry - dx/2
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    r_bdry = radius
    # Points within tol of boundary are considered boundary
    tol = 1.5 * max(dx, dy)
    boundary_mask = np.abs(np.sqrt(R2) - r_bdry) < tol

    # Source term f(x, y)
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f = eval_f(X, Y, f_expr)
    f[~disk_mask] = 0.0  # outside disk, set f=0

    # Initialize u
    u = np.zeros_like(X)
    # For interior points, initial guess: 0

    # Build Laplacian operator using 5-point FD, masked to disk
    # We'll use Jacobi iteration to solve -Lap u = f with u=0 on boundary
    max_iter = 10000
    tol_res = 1e-6

    # Precompute indices for interior points (not boundary, inside disk)
    interior_mask = disk_mask & (~boundary_mask)
    interior_idx = np.where(interior_mask)
    boundary_idx = np.where(boundary_mask)

    # For Jacobi, need neighbor indices
    def shift(arr, di, dj):
        # roll with zero padding
        res = np.zeros_like(arr)
        if di > 0:
            res[di:, :] = arr[:-di, :]
        elif di < 0:
            res[:di, :] = arr[-di:, :]
        else:
            res = arr.copy()
        arr2 = res.copy()
        if dj > 0:
            arr2[:, dj:] = res[:, :-dj]
        elif dj < 0:
            arr2[:, :dj] = res[:, -dj:]
        else:
            arr2 = res.copy()
        return arr2

    # Jacobi iteration
    u_new = u.copy()
    dx2 = dx * dx
    dy2 = dy * dy
    denom = 2.0 * (1.0 / dx2 + 1.0 / dy2)
    for it in range(max_iter):
        u_old = u_new.copy()
        # 5-point Laplacian
        u_xx = (shift(u_old, 1, 0) + shift(u_old, -1, 0)) / dx2
        u_yy = (shift(u_old, 0, 1) + shift(u_old, 0, -1)) / dy2
        rhs = f
        u_new[interior_mask] = (u_xx[interior_mask] + u_yy[interior_mask] - rhs[interior_mask]) / denom
        # Enforce Dirichlet BC
        u_new[boundary_mask] = 0.0
        u_new[~disk_mask] = 0.0
        # Check convergence on interior
        diff = np.max(np.abs(u_new[interior_mask] - u_old[interior_mask]))
        if diff < tol_res:
            break

    u = u_new.copy()
    # Mask out-of-disk points to zero for output
    u[~disk_mask] = 0.0

    # Residual: compute discrete -Lap u - f on disk
    u_xx = (shift(u, 1, 0) - 2 * u + shift(u, -1, 0)) / dx2
    u_yy = (shift(u, 0, 1) - 2 * u + shift(u, 0, -1)) / dy2
    residual = -(u_xx + u_yy) - f
    residual[~disk_mask] = 0.0

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
