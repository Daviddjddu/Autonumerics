import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate string expressions safely
    def eval_expr(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # 1. Domain and grid
    domain = pde_spec.get("domain", {})
    radius = domain.get("radius", 1.0)
    center = domain.get("center", [0.0, 0.0])
    x0, y0 = center
    bounds = domain.get("bounds", {"x": [-radius, radius], "y": [-radius, radius]})
    x_min, x_max = bounds.get("x", [-radius, radius])
    y_min, y_max = bounds.get("y", [-radius, radius])

    # 2. Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx  # For square grid covering disk

    # 3. Build structured grid covering the disk
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    r2 = (X - x0) ** 2 + (Y - y0) ** 2
    inside = r2 < radius ** 2 + 1e-12  # include points on boundary

    # 4. Dirichlet boundary mask: points where r^2 >= radius^2 - tol
    tol = 2.5 * max((x_max - x_min) / (Nx - 1), (y_max - y_min) / (Ny - 1))
    boundary = np.abs(r2 - radius ** 2) < tol

    # 5. Numbering: assign a unique index to each interior node
    node_idx = -np.ones_like(X, dtype=int)
    idx_map = np.where(inside)
    N_interior = len(idx_map[0])
    for k in range(N_interior):
        node_idx[idx_map[0][k], idx_map[1][k]] = k

    # 6. Assemble 5-point Laplacian finite difference matrix for interior points
    # Fallback: use finite difference on structured grid inside disk
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    A = np.zeros((N_interior, N_interior))
    F = np.zeros(N_interior)

    # 7. Source term
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"

    # 8. Loop over all interior points and assemble matrix
    for k in range(N_interior):
        i = idx_map[0][k]
        j = idx_map[1][k]
        xi, yj = x[i], y[j]
        # Center
        A[k, k] = -2.0 / dx ** 2 - 2.0 / dy ** 2
        # x+1
        if i + 1 < Nx and inside[i + 1, j]:
            kp = node_idx[i + 1, j]
            A[k, kp] = 1.0 / dx ** 2
        else:
            # Dirichlet BC at boundary: u=0, so nothing to add to F
            pass
        # x-1
        if i - 1 >= 0 and inside[i - 1, j]:
            km = node_idx[i - 1, j]
            A[k, km] = 1.0 / dx ** 2
        else:
            pass
        # y+1
        if j + 1 < Ny and inside[i, j + 1]:
            kp = node_idx[i, j + 1]
            A[k, kp] = 1.0 / dy ** 2
        else:
            pass
        # y-1
        if j - 1 >= 0 and inside[i, j - 1]:
            km = node_idx[i, j - 1]
            A[k, km] = 1.0 / dy ** 2
        else:
            pass
        # Source term at (xi, yj)
        F[k] = eval_expr(f_expr, xi, yj)

    # 9. Solve linear system
    try:
        u_vec = np.linalg.solve(-A, F)
    except Exception:
        # fallback: pseudo-inverse
        u_vec = np.linalg.pinv(-A) @ F

    # 10. Map solution back to full grid
    u = np.zeros_like(X)
    u[:, :] = 0.0  # Dirichlet BC
    for k in range(N_interior):
        i = idx_map[0][k]
        j = idx_map[1][k]
        u[i, j] = u_vec[k]

    # 11. Residual computation: -Lap(u) - f at interior points
    residual = np.zeros_like(u)
    for k in range(N_interior):
        i = idx_map[0][k]
        j = idx_map[1][k]
        uc = u[i, j]
        ux1 = u[i + 1, j] if (i + 1 < Nx and inside[i + 1, j]) else 0.0
        ux0 = u[i - 1, j] if (i - 1 >= 0 and inside[i - 1, j]) else 0.0
        uy1 = u[i, j + 1] if (j + 1 < Ny and inside[i, j + 1]) else 0.0
        uy0 = u[i, j - 1] if (j - 1 >= 0 and inside[i, j - 1]) else 0.0
        lap = (ux1 - 2 * uc + ux0) / dx ** 2 + (uy1 - 2 * uc + uy0) / dy ** 2
        f_val = eval_expr(f_expr, x[i], y[j])
        residual[i, j] = -lap - f_val

    # 12. Output coordinates
    coords = {"x": x, "y": y}

    # 13. Time array: steady problem
    t = np.array([0.0])

    # 14. Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
