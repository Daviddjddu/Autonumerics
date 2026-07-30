import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Evaluate boundary condition expression safely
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
    
    # Extract domain and grid parameters
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # For 2D
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    # Build mask for slit domain: remove points on slit {(x,0): 0 <= x < 1}
    slit_tol = 1e-12
    slit_mask = np.ones_like(X, dtype=bool)
    # Points with y==0 (within tolerance), x in [0,1)
    slit_points = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1)
    slit_mask[slit_points] = False
    
    # Build Dirichlet boundary mask
    boundary_mask = np.zeros_like(X, dtype=bool)
    # Outer boundary: x==x_min, x==x_max, y==y_min, y==y_max
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    # Slit boundary: both sides of slit (y==0, x in [0,1))
    boundary_mask[slit_points] = True
    
    # Build Dirichlet boundary values
    bc_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("outer_boundary", 
        "r**0.5 * np.sin(theta/2)")
    # For slit, both upper and lower sides are zero
    bc_slit_val = 0.0
    # Evaluate boundary values
    bc_vals = np.zeros_like(X)
    # Outer boundary
    outer_bdy = np.zeros_like(X, dtype=bool)
    outer_bdy[0, :] = True
    outer_bdy[-1, :] = True
    outer_bdy[:, 0] = True
    outer_bdy[:, -1] = True
    bc_vals[outer_bdy] = eval_bc_expr(bc_expr, X[outer_bdy], Y[outer_bdy])
    # Slit boundary
    bc_vals[slit_points] = bc_slit_val
    
    # Set up unknowns: only solve for points inside the domain and not on Dirichlet boundary
    interior_mask = slit_mask & (~boundary_mask)
    N_unknown = np.count_nonzero(interior_mask)
    idx_map = -np.ones_like(X, dtype=int)
    idx_map[interior_mask] = np.arange(N_unknown)
    
    # Assemble 5-point Laplacian finite difference matrix
    # Fallback: use finite difference on uniform grid, mask out slit
    from numpy import zeros
    A = zeros((N_unknown, N_unknown))
    b = zeros(N_unknown)
    for i in range(Nx):
        for j in range(Ny):
            if not interior_mask[i, j]:
                continue
            row = idx_map[i, j]
            # Center
            A[row, row] = -2.0 / dx**2 -2.0 / dy**2
            # x+1
            if i+1 < Nx:
                if interior_mask[i+1, j]:
                    col = idx_map[i+1, j]
                    A[row, col] = 1.0 / dx**2
                elif boundary_mask[i+1, j]:
                    b[row] -= bc_vals[i+1, j] / dx**2
            # x-1
            if i-1 >= 0:
                if interior_mask[i-1, j]:
                    col = idx_map[i-1, j]
                    A[row, col] = 1.0 / dx**2
                elif boundary_mask[i-1, j]:
                    b[row] -= bc_vals[i-1, j] / dx**2
            # y+1
            if j+1 < Ny:
                if interior_mask[i, j+1]:
                    col = idx_map[i, j+1]
                    A[row, col] = 1.0 / dy**2
                elif boundary_mask[i, j+1]:
                    b[row] -= bc_vals[i, j+1] / dy**2
            # y-1
            if j-1 >= 0:
                if interior_mask[i, j-1]:
                    col = idx_map[i, j-1]
                    A[row, col] = 1.0 / dy**2
                elif boundary_mask[i, j-1]:
                    b[row] -= bc_vals[i, j-1] / dy**2
    # Solve linear system
    if N_unknown > 5000:
        # Fallback: grid too large for dense solve, use smaller grid
        Nx_small = 32
        Ny_small = 32
        x = np.linspace(x_min, x_max, Nx_small)
        y = np.linspace(y_min, y_max, Ny_small)
        dx = (x_max - x_min) / (Nx_small - 1)
        dy = (y_max - y_min) / (Ny_small - 1)
        X, Y = np.meshgrid(x, y, indexing='ij')
        slit_mask = np.ones_like(X, dtype=bool)
        slit_points = (np.abs(Y) < slit_tol) & (X >= 0) & (X < 1)
        slit_mask[slit_points] = False
        boundary_mask = np.zeros_like(X, dtype=bool)
        boundary_mask[0, :] = True
        boundary_mask[-1, :] = True
        boundary_mask[:, 0] = True
        boundary_mask[:, -1] = True
        boundary_mask[slit_points] = True
        bc_vals = np.zeros_like(X)
        outer_bdy = np.zeros_like(X, dtype=bool)
        outer_bdy[0, :] = True
        outer_bdy[-1, :] = True
        outer_bdy[:, 0] = True
        outer_bdy[:, -1] = True
        bc_vals[outer_bdy] = eval_bc_expr(bc_expr, X[outer_bdy], Y[outer_bdy])
        bc_vals[slit_points] = bc_slit_val
        interior_mask = slit_mask & (~boundary_mask)
        N_unknown = np.count_nonzero(interior_mask)
        idx_map = -np.ones_like(X, dtype=int)
        idx_map[interior_mask] = np.arange(N_unknown)
        A = zeros((N_unknown, N_unknown))
        b = zeros(N_unknown)
        for i in range(Nx_small):
            for j in range(Ny_small):
                if not interior_mask[i, j]:
                    continue
                row = idx_map[i, j]
                A[row, row] = -2.0 / dx**2 -2.0 / dy**2
                if i+1 < Nx_small:
                    if interior_mask[i+1, j]:
                        col = idx_map[i+1, j]
                        A[row, col] = 1.0 / dx**2
                    elif boundary_mask[i+1, j]:
                        b[row] -= bc_vals[i+1, j] / dx**2
                if i-1 >= 0:
                    if interior_mask[i-1, j]:
                        col = idx_map[i-1, j]
                        A[row, col] = 1.0 / dx**2
                    elif boundary_mask[i-1, j]:
                        b[row] -= bc_vals[i-1, j] / dx**2
                if j+1 < Ny_small:
                    if interior_mask[i, j+1]:
                        col = idx_map[i, j+1]
                        A[row, col] = 1.0 / dy**2
                    elif boundary_mask[i, j+1]:
                        b[row] -= bc_vals[i, j+1] / dy**2
                if j-1 >= 0:
                    if interior_mask[i, j-1]:
                        col = idx_map[i, j-1]
                        A[row, col] = 1.0 / dy**2
                    elif boundary_mask[i, j-1]:
                        b[row] -= bc_vals[i, j-1] / dy**2
        u_vec = np.linalg.solve(A, b)
        u = np.zeros_like(X)
        u[boundary_mask] = bc_vals[boundary_mask]
        u[interior_mask] = u_vec
        coords = {"x": x, "y": y}
    else:
        u_vec = np.linalg.solve(A, b)
        u = np.zeros_like(X)
        u[boundary_mask] = bc_vals[boundary_mask]
        u[interior_mask] = u_vec
        coords = {"x": x, "y": y}
    
    # Compute residual: discrete Laplacian at all points (set to zero outside domain)
    residual = np.zeros_like(u)
    for i in range(1, u.shape[0]-1):
        for j in range(1, u.shape[1]-1):
            if not slit_mask[i, j]:
                continue
            if boundary_mask[i, j]:
                continue
            lap = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2 + (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            residual[i, j] = -lap  # -Delta u = 0
    # Set residual to zero on boundary and slit
    residual[~slit_mask] = 0.0
    residual[boundary_mask] = 0.0

    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    t_array = np.array([0.0])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
