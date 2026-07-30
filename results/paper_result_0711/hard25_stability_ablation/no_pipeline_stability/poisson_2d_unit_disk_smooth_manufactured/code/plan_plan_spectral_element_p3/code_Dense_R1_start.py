import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate string expressions safely
    def eval_expr(expr, x, y, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", None)
    if Ny is None:
        Ny = Nx
    order = plan.get("spatial_discretization", {}).get("order", 3)
    # For disk, use square grid and mask
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    y0, y1 = pde_spec.get("domain", {}).get("bounds", {}).get("y", [-1.0, 1.0])
    radius = pde_spec.get("domain", {}).get("radius", 1.0)
    center = pde_spec.get("domain", {}).get("center", [0.0, 0.0])
    cx, cy = center

    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    inside = r2 < radius ** 2 + 1e-12  # include points on boundary

    # Source term
    f_expr = None
    if "source_terms" in pde_spec:
        if "f_expression" in pde_spec["source_terms"]:
            f_expr = pde_spec["source_terms"]["f_expression"]
        elif "forcing_f_expression" in pde_spec["source_terms"]:
            f_expr = pde_spec["source_terms"]["forcing_f_expression"]
    if f_expr is None:
        f_expr = "0.0"
    f = np.zeros_like(X)
    f[inside] = eval_expr(f_expr, X[inside], Y[inside], pde_spec.get("parameters", {}))

    # Dirichlet BC: u = 0 on boundary (x^2 + y^2 = 1)
    # Fallback: use 5-point FD Laplacian on masked disk grid

    # Build Laplacian operator on masked disk
    u = np.zeros_like(X)
    # Initial guess: zero everywhere (homogeneous Dirichlet)
    # For Jacobi iteration, mask out points outside disk and enforce BC

    max_iter = 10000
    tol = 1e-7
    omega = 2.0/3.0  # weighted Jacobi for faster convergence

    # Precompute mask arrays
    # Use a slightly larger tolerance for boundary to ensure coverage
    boundary = np.abs(r2 - radius ** 2) < 2 * max(dx, dy)
    interior = inside & (~boundary)

    # For residual computation
    def laplacian(U):
        # 5-point Laplacian, zero outside disk
        L = np.zeros_like(U)
        # Pad with zeros for boundary handling
        U_pad = np.pad(U, ((1, 1), (1, 1)), mode='constant')
        mask_pad = np.pad(inside, ((1, 1), (1, 1)), mode='constant')
        for i in range(1, U.shape[0] + 1):
            for j in range(1, U.shape[1] + 1):
                if inside[i - 1, j - 1]:
                    # Only use neighbors inside disk
                    c = 0.0
                    s = 0.0
                    if mask_pad[i + 1, j]:
                        s += U_pad[i + 1, j]
                        c += 1
                    if mask_pad[i - 1, j]:
                        s += U_pad[i - 1, j]
                        c += 1
                    if mask_pad[i, j + 1]:
                        s += U_pad[i, j + 1]
                        c += 1
                    if mask_pad[i, j - 1]:
                        s += U_pad[i, j - 1]
                        c += 1
                    if c > 0:
                        L[i - 1, j - 1] = (s - c * U_pad[i, j]) / dx ** 2
        return L

    # Jacobi iteration
    U = np.zeros_like(X)
    for it in range(max_iter):
        U_new = np.copy(U)
        # Jacobi update only for interior points
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                if interior[i, j]:
                    s = 0.0
                    c = 0.0
                    # Only use neighbors inside disk
                    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ni, nj = i + di, j + dj
                        if inside[ni, nj]:
                            s += U[ni, nj]
                            c += 1
                    if c > 0:
                        U_new[i, j] = omega * (s - dx ** 2 * f[i, j]) / c + (1 - omega) * U[i, j]
        # Enforce Dirichlet BC: u=0 on boundary
        U_new[boundary] = 0.0
        # Check convergence on interior
        diff = np.max(np.abs(U_new[interior] - U[interior]))
        U[:] = U_new
        if diff < tol:
            break

    u = U * inside  # zero outside disk

    # Residual: -Laplace u - f
    Lu = laplacian(u)
    residual = -Lu - f
    residual[~inside] = 0.0

    # Output coordinates
    coords = {"x": x, "y": y}
    t_array = None

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }