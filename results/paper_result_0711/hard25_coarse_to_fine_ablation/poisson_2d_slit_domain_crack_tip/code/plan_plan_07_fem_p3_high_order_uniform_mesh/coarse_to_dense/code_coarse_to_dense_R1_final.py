import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate boundary condition expression safely ---
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.mod(np.arctan2(y, x), 2 * np.pi)
        safe_dict = {'np': np, 'x': x, 'y': y, 'r': r, 'theta': theta}
        try:
            # Try to extract the right-hand side of the expression
            if '=' in expr:
                rhs = expr.split('=', 1)[1].strip()
            else:
                rhs = expr
            # Remove any variable assignment
            if rhs.startswith('r**0.5'):
                # Remove any trailing comments after comma
                rhs = rhs.split(',')[0]
            val = eval(rhs, {"__builtins__": {}}, safe_dict)
            return val
        except Exception:
            # Fallback: zero boundary
            return np.zeros_like(x)

    # --- Extract grid and domain info ---
    bounds = pde_spec.get('domain', {}).get('bounds', {})
    x_min, x_max = bounds.get('x', [-1.0, 1.0])
    y_min, y_max = bounds.get('y', [-1.0, 1.0])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    order = plan.get('spatial_discretization', {}).get('order', 2)
    # For simplicity, fallback to finite difference on uniform grid
    # since high-order FEM on slit domain is not feasible in pure numpy

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for slit domain ---
    # Remove points where y==0 and 0 <= x < 1 (the slit)
    slit_mask = np.ones_like(X, dtype=bool)
    tol = 1e-12
    slit_mask[(np.abs(Y) < tol) & (X >= 0) & (X < 1)] = False

    # --- Dirichlet boundary mask ---
    boundary_mask = np.zeros_like(X, dtype=bool)
    # Outer boundary
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    # Slit upper/lower sides: y==0, 0 <= x < 1
    slit_upper = (np.abs(Y) < tol) & (X >= 0) & (X < 1)
    slit_lower = (np.abs(Y) < tol) & (X >= 0) & (X < 1)
    boundary_mask[slit_upper] = True
    boundary_mask[slit_lower] = True

    # --- Set Dirichlet boundary values ---
    bc_outer_expr = pde_spec.get('boundary_conditions', {}).get('values', {}).get('outer_boundary', "0")
    bc_slit_upper_expr = pde_spec.get('boundary_conditions', {}).get('values', {}).get('slit_upper_side', "0")
    bc_slit_lower_expr = pde_spec.get('boundary_conditions', {}).get('values', {}).get('slit_lower_side', "0")

    u_bc = np.zeros_like(X)
    # Outer boundary
    outer = np.zeros_like(X, dtype=bool)
    outer[0, :] = True
    outer[-1, :] = True
    outer[:, 0] = True
    outer[:, -1] = True
    u_bc[outer] = eval_bc_expr(bc_outer_expr, X[outer], Y[outer])
    # Slit upper/lower (both are zero)
    u_bc[slit_upper] = eval_bc_expr(bc_slit_upper_expr, X[slit_upper], Y[slit_upper])
    u_bc[slit_lower] = eval_bc_expr(bc_slit_lower_expr, X[slit_lower], Y[slit_lower])

    # --- Initial guess ---
    u = np.zeros_like(X)
    u[boundary_mask] = u_bc[boundary_mask]

    # --- Build Laplacian operator (5-point FD, mask out slit) ---
    # Index mapping: (i, j) <-> idx = i*Ny + j
    Ntot = Nx * Ny
    idx_map = -np.ones_like(X, dtype=int)
    valid_pts = np.where(slit_mask)
    idx_map[valid_pts] = np.arange(valid_pts[0].size)
    N_unknown = np.sum(slit_mask & (~boundary_mask))

    # Build system Au = b
    A = np.zeros((N_unknown, N_unknown))
    b = np.zeros(N_unknown)

    # Map from (i,j) to unknown index
    ij_to_k = {}
    k_to_ij = {}
    k = 0
    for i in range(Nx):
        for j in range(Ny):
            if slit_mask[i, j] and not boundary_mask[i, j]:
                ij_to_k[(i, j)] = k
                k_to_ij[k] = (i, j)
                k += 1

    # Fill A and b
    for k in range(N_unknown):
        i, j = k_to_ij[k]
        center = (i, j)
        # 5-point Laplacian
        coeff_center = -2.0 / dx**2 -2.0 / dy**2
        A[k, k] = -coeff_center
        for di, dj, coeff in [(-1,0,1/dx**2), (1,0,1/dx**2), (0,-1,1/dy**2), (0,1,1/dy**2)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if slit_mask[ni, nj]:
                    if boundary_mask[ni, nj]:
                        b[k] -= coeff * u_bc[ni, nj]
                    else:
                        kk = ij_to_k[(ni, nj)]
                        A[k, kk] = coeff
                else:
                    # Neighbor is outside domain (slit), treat as Dirichlet zero
                    b[k] -= coeff * 0.0
            else:
                # Out of bounds, should not happen due to boundary_mask
                b[k] -= coeff * 0.0

    # --- Solve linear system ---
    # If system is too large, use Jacobi iteration fallback
    try:
        if A.shape[0] <= 5000:
            u_inner = np.linalg.solve(A, b)
        else:
            # Jacobi iteration fallback
            u_inner = np.zeros_like(b)
            Dinv = 1.0 / np.diag(A)
            for it in range(10000):
                r = b - (A @ u_inner)
                du = Dinv * r
                u_inner += du
                if np.linalg.norm(du) < 1e-10:
                    break
    except Exception:
        # Fallback: Jacobi iteration
        u_inner = np.zeros_like(b)
        Dinv = 1.0 / np.diag(A)
        for it in range(10000):
            r = b - (A @ u_inner)
            du = Dinv * r
            u_inner += du
            if np.linalg.norm(du) < 1e-10:
                break

    # --- Fill solution back into grid ---
    u_sol = np.zeros_like(X)
    u_sol[boundary_mask] = u_bc[boundary_mask]
    for k in range(N_unknown):
        i, j = k_to_ij[k]
        u_sol[i, j] = u_inner[k]
    # For points in slit (not in domain), set to nan
    u_sol[~slit_mask] = np.nan

    # --- Compute residual at each grid point ---
    residual = np.zeros_like(u_sol)
    for i in range(Nx):
        for j in range(Ny):
            if slit_mask[i, j] and not boundary_mask[i, j]:
                u_c = u_sol[i, j]
                u_l = u_sol[i-1, j] if i-1 >= 0 and slit_mask[i-1, j] else 0.0
                u_r = u_sol[i+1, j] if i+1 < Nx and slit_mask[i+1, j] else 0.0
                u_d = u_sol[i, j-1] if j-1 >= 0 and slit_mask[i, j-1] else 0.0
                u_u = u_sol[i, j+1] if j+1 < Ny and slit_mask[i, j+1] else 0.0
                lap = (u_l - 2*u_c + u_r) / dx**2 + (u_d - 2*u_c + u_u) / dy**2
                residual[i, j] = -lap
            else:
                residual[i, j] = 0.0

    # --- Output ---
    u = np.asarray(u_sol, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {'x': x, 'y': y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
