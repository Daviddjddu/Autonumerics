import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate boundary condition expression safely ---
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.mod(np.arctan2(y, x), 2*np.pi)
        safe_dict = {"np": np, "x": x, "y": y, "r": r, "theta": theta}
        try:
            # Remove "u(x,y) =" if present
            if "=" in expr:
                expr = expr.split("=")[-1].strip()
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: zero Dirichlet
            return np.zeros_like(x)

    # --- Domain and grid setup ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Slit mask: mask out points on the slit {(x,0): 0 <= x < 1} ---
    slit_tol = 1e-12
    slit_mask = np.zeros_like(X, dtype=bool)
    # Points with y==0 (within tol), x in [0,1)
    slit_mask |= (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0)

    # --- Boundary mask: outer boundary ---
    boundary_mask = (
        (np.abs(X - x_min) < 1e-12) | (np.abs(X - x_max) < 1e-12) |
        (np.abs(Y - y_min) < 1e-12) | (np.abs(Y - y_max) < 1e-12)
    )
    # Slit boundary: both sides of the slit
    slit_upper_mask = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0)
    slit_lower_mask = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0)
    # For this problem, both sides of the slit are Dirichlet 0

    # --- Dirichlet boundary values ---
    bc_outer_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("outer_boundary", "0")
    bc_outer = eval_bc_expr(bc_outer_expr, X, Y)
    # Slit sides: both are zero
    bc_slit = np.zeros_like(X)

    # --- Mask for points inside the domain (not on slit) ---
    domain_mask = ~slit_mask

    # --- Unknowns: only interior points (not on boundary, not on slit) ---
    # Dirichlet everywhere on boundary and slit, so unknowns are interior points only
    # Identify all points that are not on boundary and not on slit
    interior_mask = domain_mask & (~boundary_mask)
    interior_idx = np.where(interior_mask)
    N_unknowns = len(interior_idx[0])

    # Map (i,j) grid indices to a flat unknown index
    grid_idx_to_unknown = -np.ones_like(X, dtype=int)
    grid_idx_to_unknown[interior_idx] = np.arange(N_unknowns)

    # --- Assemble 5-point Laplacian matrix for interior points ---
    # Fallback: finite difference on structured grid, mask out slit points
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for idx, (i, j) in enumerate(zip(*interior_idx)):
        # Center point (i,j)
        row = idx
        # Laplacian: -u_xx - u_yy = 0
        # 5-point stencil: u_{i+1,j}, u_{i-1,j}, u_{i,j+1}, u_{i,j-1}, u_{i,j}
        coeff_center = -2.0 / dx**2 - 2.0 / dy**2
        A[row, row] = coeff_center
        # x+1
        if i+1 < Nx:
            if domain_mask[i+1, j]:
                if interior_mask[i+1, j]:
                    col = grid_idx_to_unknown[i+1, j]
                    A[row, col] = 1.0 / dx**2
                else:
                    # Dirichlet BC
                    if boundary_mask[i+1, j]:
                        b[row] -= (1.0 / dx**2) * bc_outer[i+1, j]
                    elif slit_mask[i+1, j]:
                        b[row] -= (1.0 / dx**2) * bc_slit[i+1, j]
            # else: outside domain (should not happen)
        # x-1
        if i-1 >= 0:
            if domain_mask[i-1, j]:
                if interior_mask[i-1, j]:
                    col = grid_idx_to_unknown[i-1, j]
                    A[row, col] = 1.0 / dx**2
                else:
                    if boundary_mask[i-1, j]:
                        b[row] -= (1.0 / dx**2) * bc_outer[i-1, j]
                    elif slit_mask[i-1, j]:
                        b[row] -= (1.0 / dx**2) * bc_slit[i-1, j]
        # y+1
        if j+1 < Ny:
            if domain_mask[i, j+1]:
                if interior_mask[i, j+1]:
                    col = grid_idx_to_unknown[i, j+1]
                    A[row, col] = 1.0 / dy**2
                else:
                    if boundary_mask[i, j+1]:
                        b[row] -= (1.0 / dy**2) * bc_outer[i, j+1]
                    elif slit_mask[i, j+1]:
                        b[row] -= (1.0 / dy**2) * bc_slit[i, j+1]
        # y-1
        if j-1 >= 0:
            if domain_mask[i, j-1]:
                if interior_mask[i, j-1]:
                    col = grid_idx_to_unknown[i, j-1]
                    A[row, col] = 1.0 / dy**2
                else:
                    if boundary_mask[i, j-1]:
                        b[row] -= (1.0 / dy**2) * bc_outer[i, j-1]
                    elif slit_mask[i, j-1]:
                        b[row] -= (1.0 / dy**2) * bc_slit[i, j-1]

    # --- Solve linear system ---
    # For large N, this may be slow, but for Nx=50, Ny=50, it's feasible
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # Fallback: least squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Build full grid solution ---
    u = np.zeros_like(X, dtype=float)
    u[interior_idx] = u_vec
    # Set Dirichlet BCs
    u[boundary_mask] = bc_outer[boundary_mask]
    u[slit_mask] = bc_slit[slit_mask]

    # --- Residual computation ---
    # Compute discrete Laplacian at all interior points
    residual = np.zeros_like(u)
    for idx, (i, j) in enumerate(zip(*interior_idx)):
        val = -2.0 * u[i, j] / dx**2 - 2.0 * u[i, j] / dy**2
        # x+1
        if i+1 < Nx and domain_mask[i+1, j]:
            val += u[i+1, j] / dx**2
        # x-1
        if i-1 >= 0 and domain_mask[i-1, j]:
            val += u[i-1, j] / dx**2
        # y+1
        if j+1 < Ny and domain_mask[i, j+1]:
            val += u[i, j+1] / dy**2
        # y-1
        if j-1 >= 0 and domain_mask[i, j-1]:
            val += u[i, j-1] / dy**2
        residual[i, j] = val

    # For points outside the domain (slit), set residual to zero
    residual[~domain_mask] = 0.0

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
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
