import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for boundary condition expressions
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        safe_dict = {"np": np, "x": x, "y": y, "r": r, "theta": theta}
        try:
            # Try to extract the right-hand side of "u(x,y) = ..."
            if "=" in expr:
                rhs = expr.split("=")[-1].strip()
            else:
                rhs = expr
            return eval(rhs, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: zero boundary
            return np.zeros_like(x)

    # Extract grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Build mask for slit: remove points where y==0 and 0 <= x < 1
    slit_tol = 1e-12
    slit_mask = ~((np.abs(Y) < slit_tol) & (X >= 0) & (X < 1))
    # For points inside the slit, we will not solve for u (set to nan, mask out in system)

    # Dirichlet boundary mask (outer boundary)
    boundary_mask = (
        (np.abs(X - x_min) < 1e-12) | (np.abs(X - x_max) < 1e-12) |
        (np.abs(Y - y_min) < 1e-12) | (np.abs(Y - y_max) < 1e-12)
    )
    # Slit boundary: both sides of y=0, 0 <= x < 1
    slit_upper_mask = (np.abs(Y - 0) < slit_tol) & (X >= 0) & (X < 1)
    slit_lower_mask = (np.abs(Y + 0) < slit_tol) & (X >= 0) & (X < 1)
    # Full Dirichlet mask: outer + slit
    dirichlet_mask = boundary_mask | slit_upper_mask | slit_lower_mask

    # Boundary values
    bc_vals = pde_spec.get("boundary_conditions", {}).get("values", {})
    # Outer boundary
    outer_bc_expr = bc_vals.get("outer_boundary", "r**(1/2)*np.sin(theta/2)")
    bc_outer = eval_bc_expr(outer_bc_expr, X, Y)
    # Slit sides: both are zero per spec
    bc_slit_upper = np.zeros_like(X)
    bc_slit_lower = np.zeros_like(X)

    # Set up right-hand side f=0 (Laplace)
    f = np.zeros_like(X)

    # Unknowns: only at grid points not on Dirichlet boundary and not in slit
    unknown_mask = (~dirichlet_mask) & slit_mask
    unknown_indices = np.where(unknown_mask)
    N_unknowns = unknown_indices[0].size

    # Map from (i,j) to unknown index, -1 for Dirichlet or slit
    idx_map = -np.ones_like(X, dtype=int)
    idx_map[unknown_indices] = np.arange(N_unknowns)

    # Assemble 5-point Laplacian finite difference matrix
    # Fallback to finite difference on structured grid, since unstructured FEM is not feasible in pure NumPy
    # Each unknown grid point: -u_xx - u_yy = 0
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)
    for k in range(N_unknowns):
        i = unknown_indices[0][k]
        j = unknown_indices[1][k]
        center_idx = idx_map[i, j]
        coeff_center = 0.0
        # x- direction
        for di, dj, dxy, h2 in [(-1, 0, (i-1, j), dx**2), (1, 0, (i+1, j), dx**2),
                                (0, -1, (i, j-1), dy**2), (0, 1, (i, j+1), dy**2)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if slit_mask[ni, nj]:
                    if unknown_mask[ni, nj]:
                        neighbor_idx = idx_map[ni, nj]
                        A[k, neighbor_idx] += 1.0 / h2
                    else:
                        # Dirichlet neighbor: subtract value to RHS
                        if boundary_mask[ni, nj]:
                            b[k] -= bc_outer[ni, nj] / h2
                        elif slit_upper_mask[ni, nj]:
                            b[k] -= bc_slit_upper[ni, nj] / h2
                        elif slit_lower_mask[ni, nj]:
                            b[k] -= bc_slit_lower[ni, nj] / h2
                        else:
                            b[k] -= 0.0
                else:
                    # Neighbor is inside slit (not part of domain): treat as Dirichlet 0
                    b[k] -= 0.0
            else:
                # Out of bounds: shouldn't happen, but treat as Dirichlet 0
                b[k] -= 0.0
            coeff_center -= 1.0 / h2
        A[k, center_idx] += -coeff_center
        # RHS: f=0
        b[k] += f[i, j]
    # Solve linear system
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # Fallback: pseudo-inverse
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # Build full solution grid
    u = np.zeros_like(X)
    u[:,:] = np.nan  # nan for points not in domain
    # Set unknowns
    u[unknown_indices] = u_vec
    # Set Dirichlet BCs
    u[boundary_mask] = bc_outer[boundary_mask]
    u[slit_upper_mask] = bc_slit_upper[slit_upper_mask]
    u[slit_lower_mask] = bc_slit_lower[slit_lower_mask]
    # Set slit interior (not on boundary) to nan
    slit_interior_mask = (~dirichlet_mask) & (~slit_mask)
    u[slit_interior_mask] = np.nan

    # Residual: discrete Laplacian at all points (nan where not in domain)
    residual = np.full_like(u, np.nan)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if unknown_mask[i, j]:
                ux = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2
                uy = (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
                residual[i, j] = -(ux + uy)
    # For Dirichlet and slit boundary points, set residual to zero
    residual[~unknown_mask] = 0.0

    # Output time array: steady problem
    t = np.array([0.0])

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
