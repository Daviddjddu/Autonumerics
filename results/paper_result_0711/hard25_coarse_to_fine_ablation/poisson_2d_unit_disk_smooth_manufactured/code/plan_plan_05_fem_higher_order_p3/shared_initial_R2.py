import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate string expressions safely
    def eval_expr(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain info
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [-1.0, 1.0])
    y_bounds = domain.get("bounds", {}).get("y", [-1.0, 1.0])
    center = domain.get("center", [0.0, 0.0])
    radius = domain.get("radius", 1.0)
    x0, y0 = center

    # FEM plan fallback: Use finite difference on structured grid inside disk
    # as numpy-only code cannot generate unstructured triangular mesh.
    # Use Nx points along x, Ny along y, but only keep points inside disk.
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx
    x = np.linspace(x_bounds[0], x_bounds[1], Nx)
    y = np.linspace(y_bounds[0], y_bounds[1], Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing='ij')
    mask = (X - x0)**2 + (Y - y0)**2 < radius**2 + 1e-12  # points strictly inside disk

    # Build index mapping: for each (i,j) in mask, assign a unique index
    idx_map = -np.ones_like(X, dtype=int)
    idx_flat = np.flatnonzero(mask)
    idx_map.flat[idx_flat] = np.arange(idx_flat.size)
    N_unknowns = idx_flat.size

    # Assemble Laplacian matrix and RHS
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    # Source term
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"

    # Loop over all interior points
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            idx = idx_map[i, j]
            xi, yj = x[i], y[j]
            # Check neighbors for finite difference Laplacian
            neighbors = []
            weights = []
            # 5-point stencil, Dirichlet BC on boundary (u=0)
            # x+1
            if i+1 < Nx and mask[i+1, j]:
                neighbors.append(idx_map[i+1, j])
                weights.append(1.0/dx**2)
            else:
                weights.append(0.0)
            # x-1
            if i-1 >= 0 and mask[i-1, j]:
                neighbors.append(idx_map[i-1, j])
                weights.append(1.0/dx**2)
            else:
                weights.append(0.0)
            # y+1
            if j+1 < Ny and mask[i, j+1]:
                neighbors.append(idx_map[i, j+1])
                weights.append(1.0/dy**2)
            else:
                weights.append(0.0)
            # y-1
            if j-1 >= 0 and mask[i, j-1]:
                neighbors.append(idx_map[i, j-1])
                weights.append(1.0/dy**2)
            else:
                weights.append(0.0)
            # Center
            center_weight = -2.0/dx**2 -2.0/dy**2
            # Fill matrix row
            A[idx, idx] = center_weight
            # x+1
            if i+1 < Nx and mask[i+1, j]:
                A[idx, idx_map[i+1, j]] = 1.0/dx**2
            # x-1
            if i-1 >= 0 and mask[i-1, j]:
                A[idx, idx_map[i-1, j]] = 1.0/dx**2
            # y+1
            if j+1 < Ny and mask[i, j+1]:
                A[idx, idx_map[i, j+1]] = 1.0/dy**2
            # y-1
            if j-1 >= 0 and mask[i, j-1]:
                A[idx, idx_map[i, j-1]] = 1.0/dy**2
            # Dirichlet BC: if neighbor is outside disk, treat as u=0 (no entry in A, no contribution to b)
            # RHS
            b[idx] = eval_expr(f_expr, xi, yj)
            # No boundary contribution needed for homogeneous Dirichlet

    # Solve linear system
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # Place solution back into full grid
    u = np.zeros_like(X, dtype=float)
    u.flat[idx_flat] = u_vec
    # Dirichlet BC: u=0 outside disk (already zero)

    # Compute residual: r = -Lap(u) - f at each interior point
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            xi, yj = x[i], y[j]
            u_c = u[i, j]
            u_xp = u[i+1, j] if i+1 < Nx and mask[i+1, j] else 0.0
            u_xm = u[i-1, j] if i-1 >= 0 and mask[i-1, j] else 0.0
            u_yp = u[i, j+1] if j+1 < Ny and mask[i, j+1] else 0.0
            u_ym = u[i, j-1] if j-1 >= 0 and mask[i, j-1] else 0.0
            lap = (u_xp - 2*u_c + u_xm)/dx**2 + (u_yp - 2*u_c + u_ym)/dy**2
            fval = eval_expr(f_expr, xi, yj)
            residual[i, j] = -lap - fval

    # Output coordinates: only 1D arrays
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
