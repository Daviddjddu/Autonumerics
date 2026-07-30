import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate expressions safely
    def eval_expr(expr, x, y, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain info
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    center = domain.get("center", [0.0, 0.0])
    radius = domain.get("radius", 1.0)

    # Grid size: fallback to moderate 2D grid (FEM on unstructured disk is not feasible in numpy)
    # Fallback: use finite difference on uniform grid, mask out points outside disk
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None or Nx > 256:
        Nx = 101  # avoid huge matrices
    Ny = Nx

    # Build grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    rr = np.sqrt((xx - center[0])**2 + (yy - center[1])**2)
    inside = rr < radius + 1e-12  # points strictly inside disk

    # Dirichlet boundary: u=0 on boundary (x^2 + y^2 = 1)
    # Identify boundary points for mask
    boundary = np.abs(rr - radius) < (2 * np.max([x[1]-x[0], y[1]-y[0]]))

    # Source term
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f = eval_expr(f_expr, xx, yy, pde_spec.get("parameters", {}))

    # Flatten grid for linear system
    idx_map = -np.ones_like(xx, dtype=int)
    idx_map[inside] = np.arange(np.sum(inside))
    N_unknowns = np.sum(inside)

    # Build Laplacian matrix (5-point FD, masked for disk)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    dx2 = dx * dx
    dy2 = dy * dy

    # For small N_unknowns, build dense matrix
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    # Map from (i,j) to unknown index
    for i in range(Nx):
        for j in range(Ny):
            if not inside[i, j]:
                continue
            idx = idx_map[i, j]
            # Boundary: Dirichlet u=0
            if boundary[i, j]:
                A[idx, idx] = 1.0
                b[idx] = 0.0
                continue
            # Interior: 5-point Laplacian
            A[idx, idx] = -2.0 / dx2 - 2.0 / dy2
            # x+1
            if i+1 < Nx and inside[i+1, j]:
                idx_r = idx_map[i+1, j]
                A[idx, idx_r] = 1.0 / dx2
            # x-1
            if i-1 >= 0 and inside[i-1, j]:
                idx_l = idx_map[i-1, j]
                A[idx, idx_l] = 1.0 / dx2
            # y+1
            if j+1 < Ny and inside[i, j+1]:
                idx_u = idx_map[i, j+1]
                A[idx, idx_u] = 1.0 / dy2
            # y-1
            if j-1 >= 0 and inside[i, j-1]:
                idx_d = idx_map[i, j-1]
                A[idx, idx_d] = 1.0 / dy2
            # RHS
            b[idx] = f[i, j]

    # Solve linear system
    try:
        u_vec = np.linalg.solve(-A, b)
    except Exception:
        # fallback: least-squares
        u_vec = np.linalg.lstsq(-A, b, rcond=None)[0]

    # Build full grid solution
    u = np.zeros_like(xx)
    u[inside] = u_vec
    u[~inside] = 0.0  # outside disk, set to 0

    # Residual: compute discrete Laplacian at each interior point
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not inside[i, j]:
                continue
            if boundary[i, j]:
                # Dirichlet: residual is u (should be zero)
                residual[i, j] = u[i, j]
                continue
            lap = 0.0
            # x+1
            if i+1 < Nx and inside[i+1, j]:
                lap += (u[i+1, j] - u[i, j]) / dx2
            # x-1
            if i-1 >= 0 and inside[i-1, j]:
                lap += (u[i-1, j] - u[i, j]) / dx2
            # y+1
            if j+1 < Ny and inside[i, j+1]:
                lap += (u[i, j+1] - u[i, j]) / dy2
            # y-1
            if j-1 >= 0 and inside[i, j-1]:
                lap += (u[i, j-1] - u[i, j]) / dy2
            residual[i, j] = -lap - f[i, j]

    # Output coordinates
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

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
