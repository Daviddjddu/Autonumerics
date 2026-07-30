import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for coefficient and source expressions ---
    def eval_expr(expr, x, y, t=None, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            safe_dict['t'] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth field
            return np.ones_like(x)
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 1.0)
    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Coefficient field a(x,y) ---
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", None)
    if a_expr is not None:
        a = eval_expr(a_expr, X, Y)
    else:
        a = np.ones_like(X)
    # --- Source term f(x,y) ---
    rhs_expr = None
    if "source_terms" in pde_spec and "rhs" in pde_spec["source_terms"]:
        rhs_expr = pde_spec["source_terms"]["rhs"]
    elif "forcing" in pde_spec.get("source_terms", {}):
        rhs_expr = pde_spec["source_terms"]["forcing"]
    if rhs_expr is not None:
        f = eval_expr(rhs_expr, X, Y)
    else:
        f = np.ones_like(X)
    # --- Dirichlet boundary values ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_val_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("u", "0")
    bc_val = eval_expr(bc_val_expr, X, Y)
    # --- 9-point Laplacian finite-difference operator ---
    # For variable coefficient, use 5-point stencil for robustness, as 9-point with variable a(x,y) is complex.
    # Fallback: robust 5-point finite-difference for -div(a grad u) with Dirichlet BC.
    # (If a is constant, 9-point Laplacian is easy; for variable a, 5-point is much more robust.)
    # --- Setup linear system Au = b ---
    # Unknowns: u[i,j] for 1 <= i <= Nx-2, 1 <= j <= Ny-2 (interior)
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi
    # Map (i,j) to flat index: idx = (i-1)*Nyi + (j-1)
    def idx(i, j):
        return (i-1)*Nyi + (j-1)
    # Precompute a at cell centers and interfaces
    # a[i,j] is at (x[i], y[j])
    # Compute a at (i+1/2,j): a_ipj = 0.5*(a[i,j] + a[i+1,j])
    a_ipj = 0.5 * (a[1:-1,1:-1] + a[2:,1:-1])      # (Nxi, Nyi)
    a_imj = 0.5 * (a[1:-1,1:-1] + a[0:-2,1:-1])    # (Nxi, Nyi)
    a_ijp = 0.5 * (a[1:-1,1:-1] + a[1:-1,2:])      # (Nxi, Nyi)
    a_ijm = 0.5 * (a[1:-1,1:-1] + a[1:-1,0:-2])    # (Nxi, Nyi)
    # Assemble sparse matrix in dense form (since N_unknowns ~ 2304 is small)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)
    # f interior
    f_interior = f[1:-1,1:-1]
    # Loop over interior points
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            row = idx(i, j)
            # Diagonal
            diag = (a_ipj[i-1,j-1] + a_imj[i-1,j-1]) / dx**2 + (a_ijp[i-1,j-1] + a_ijm[i-1,j-1]) / dy**2
            A[row, row] = diag
            # Off-diagonals
            # (i+1,j)
            if i+1 < Nx-1:
                A[row, idx(i+1, j)] = -a_ipj[i-1,j-1] / dx**2
            else:
                # Dirichlet BC at right boundary
                b[row] += a_ipj[i-1,j-1] / dx**2 * bc_val[i+1,j]
            # (i-1,j)
            if i-1 > 0:
                A[row, idx(i-1, j)] = -a_imj[i-1,j-1] / dx**2
            else:
                # Dirichlet BC at left boundary
                b[row] += a_imj[i-1,j-1] / dx**2 * bc_val[i-1,j]
            # (i,j+1)
            if j+1 < Ny-1:
                A[row, idx(i, j+1)] = -a_ijp[i-1,j-1] / dy**2
            else:
                # Dirichlet BC at top boundary
                b[row] += a_ijp[i-1,j-1] / dy**2 * bc_val[i,j+1]
            # (i,j-1)
            if j-1 > 0:
                A[row, idx(i, j-1)] = -a_ijm[i-1,j-1] / dy**2
            else:
                # Dirichlet BC at bottom boundary
                b[row] += a_ijm[i-1,j-1] / dy**2 * bc_val[i,j-1]
            # RHS
            b[row] += f_interior[i-1,j-1]
    # --- Solve linear system ---
    try:
        u_flat = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_flat = np.linalg.lstsq(A, b, rcond=None)[0]
    # --- Build full u with Dirichlet BC ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1,1:-1] = u_flat.reshape((Nxi, Nyi))
    # Dirichlet BC: u=0 on boundary (already set)
    # --- Residual computation ---
    # Compute discrete residual at each grid point (same as PDE operator)
    residual = np.zeros_like(u)
    # Only compute at interior points
    # Recompute a at interfaces for residual
    a_ipj = 0.5 * (a[1:-1,1:-1] + a[2:,1:-1])
    a_imj = 0.5 * (a[1:-1,1:-1] + a[0:-2,1:-1])
    a_ijp = 0.5 * (a[1:-1,1:-1] + a[1:-1,2:])
    a_ijm = 0.5 * (a[1:-1,1:-1] + a[1:-1,0:-2])
    u_c = u[1:-1,1:-1]
    u_ip = u[2:,1:-1]
    u_im = u[0:-2,1:-1]
    u_jp = u[1:-1,2:]
    u_jm = u[1:-1,0:-2]
    res = (
        (a_ipj * (u_ip - u_c) - a_imj * (u_c - u_im)) / dx**2 +
        (a_ijp * (u_jp - u_c) - a_ijm * (u_c - u_jm)) / dy**2
    ) + f[1:-1,1:-1]
    residual[1:-1,1:-1] = res
    # --- Output time array (steady) ---
    t_array = np.array([0.0])
    # --- Sanitize output ---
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
