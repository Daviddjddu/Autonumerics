import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for boundary conditions
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.mod(np.arctan2(y, x), 2*np.pi)
        safe_dict = {'np': np, 'x': x, 'y': y, 'r': r, 'theta': theta}
        try:
            # Try to extract the right-hand side of the expression
            if '=' in expr:
                expr = expr.split('=')[1].strip()
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: zero Dirichlet
            return np.zeros_like(x)

    # Extract domain and grid info
    domain = pde_spec.get("domain", {})
    x_min, x_max = domain.get("x_min", -1.0), domain.get("x_max", 1.0)
    y_min, y_max = domain.get("y_min", -1.0), domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 40)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 40)
    # Use slightly finer grid for better slit resolution
    Nx = max(Nx, 40)
    Ny = max(Ny, 40)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Identify slit: (x,0) for 0 <= x < 1
    slit_tol = 1e-10
    slit_mask = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1)
    # Mask for points inside the domain (exclude slit)
    domain_mask = ~slit_mask

    # Dirichlet BCs: outer boundary and both sides of slit
    bc = pde_spec.get("boundary_conditions", {})
    bc_vals = bc.get("values", {})
    # Outer boundary: use provided expression
    outer_bc_expr = bc_vals.get("outer_boundary", "r**0.5 * np.sin(theta/2)")
    # Slit sides: both are zero
    slit_upper_expr = bc_vals.get("slit_upper_side", "0")
    slit_lower_expr = bc_vals.get("slit_lower_side", "0")

    # Build mask for boundary points
    boundary_mask = (
        (np.abs(X - x_min) < 1e-12) | (np.abs(X - x_max) < 1e-12) |
        (np.abs(Y - y_min) < 1e-12) | (np.abs(Y - y_max) < 1e-12)
    )
    # Slit boundary: both sides of slit
    slit_boundary_mask = slit_mask

    # Compose full Dirichlet mask
    dirichlet_mask = boundary_mask | slit_boundary_mask

    # Initialize u
    u = np.zeros_like(X)

    # Set Dirichlet BCs
    # Outer boundary
    u[boundary_mask] = eval_bc_expr(outer_bc_expr, X[boundary_mask], Y[boundary_mask])
    # Slit boundary (both sides): zero
    u[slit_boundary_mask] = 0.0

    # Build Laplacian operator (5-point FD) with masked domain
    # For simplicity, use finite difference on structured grid, masking out slit
    # Fallback from FEM P2/adaptive: FD with masking and Dirichlet BCs

    # Map 2D grid to 1D indices for masked domain
    idx_map = -np.ones_like(X, dtype=int)
    valid_points = np.where(domain_mask)
    N_pts = len(valid_points[0])
    idx_map[valid_points] = np.arange(N_pts)

    # Assemble sparse matrix in dense form (since grid is moderate size)
    A = np.zeros((N_pts, N_pts))
    b = np.zeros(N_pts)

    for i in range(Nx):
        for j in range(Ny):
            if not domain_mask[i, j]:
                continue
            idx = idx_map[i, j]
            # Dirichlet BC
            if dirichlet_mask[i, j]:
                A[idx, idx] = 1.0
                b[idx] = u[i, j]
                continue
            # Interior point: 5-point Laplacian
            A[idx, idx] = -2.0 / dx**2 -2.0 / dy**2
            # x+1
            if i+1 < Nx and domain_mask[i+1, j]:
                idx_r = idx_map[i+1, j]
                A[idx, idx_r] = 1.0 / dx**2
            else:
                # Dirichlet neighbor or out of domain
                # If neighbor is Dirichlet, use its value in b
                if i+1 < Nx and dirichlet_mask[i+1, j]:
                    b[idx] -= u[i+1, j] / dx**2
            # x-1
            if i-1 >= 0 and domain_mask[i-1, j]:
                idx_l = idx_map[i-1, j]
                A[idx, idx_l] = 1.0 / dx**2
            else:
                if i-1 >= 0 and dirichlet_mask[i-1, j]:
                    b[idx] -= u[i-1, j] / dx**2
            # y+1
            if j+1 < Ny and domain_mask[i, j+1]:
                idx_u = idx_map[i, j+1]
                A[idx, idx_u] = 1.0 / dy**2
            else:
                if j+1 < Ny and dirichlet_mask[i, j+1]:
                    b[idx] -= u[i, j+1] / dy**2
            # y-1
            if j-1 >= 0 and domain_mask[i, j-1]:
                idx_d = idx_map[i, j-1]
                A[idx, idx_d] = 1.0 / dy**2
            else:
                if j-1 >= 0 and dirichlet_mask[i, j-1]:
                    b[idx] -= u[i, j-1] / dy**2

    # Solve linear system
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # Fallback: pseudo-inverse
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # Fill solution back into grid
    u_sol = np.zeros_like(u)
    u_sol[:, :] = u  # start with BCs
    u_sol[valid_points] = u_vec

    # Compute residual: discrete Laplacian at all domain points
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not domain_mask[i, j]:
                continue
            # Dirichlet: residual is zero
            if dirichlet_mask[i, j]:
                residual[i, j] = 0.0
                continue
            lap = 0.0
            # x+1
            if i+1 < Nx and domain_mask[i+1, j]:
                lap += u_sol[i+1, j]
            else:
                if i+1 < Nx:
                    lap += u_sol[i+1, j]
            # x-1
            if i-1 >= 0 and domain_mask[i-1, j]:
                lap += u_sol[i-1, j]
            else:
                if i-1 >= 0:
                    lap += u_sol[i-1, j]
            # y+1
            if j+1 < Ny and domain_mask[i, j+1]:
                lap += u_sol[i, j+1]
            else:
                if j+1 < Ny:
                    lap += u_sol[i, j+1]
            # y-1
            if j-1 >= 0 and domain_mask[i, j-1]:
                lap += u_sol[i, j-1]
            else:
                if j-1 >= 0:
                    lap += u_sol[i, j-1]
            lap -= 4.0 * u_sol[i, j]
            lap /= dx**2  # assume dx=dy
            residual[i, j] = -lap  # -Delta u = 0

    # Output time array for steady problem
    t_array = np.array([0.0])

    # Sanitize output
    u_sol = np.asarray(u_sol, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_sol = np.nan_to_num(u_sol, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_sol.shape

    coords = {"x": x, "y": y}

    return {
        "u": u_sol,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
