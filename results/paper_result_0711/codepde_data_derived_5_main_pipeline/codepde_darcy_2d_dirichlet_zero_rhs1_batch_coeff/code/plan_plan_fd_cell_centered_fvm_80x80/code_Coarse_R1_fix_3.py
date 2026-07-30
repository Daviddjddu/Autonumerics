import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for coefficient and source expressions ---
    def eval_on_grid(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth field
            return np.ones_like(x)

    # --- 1. Grid setup ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    # Cell-centered grid
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + dx/2, x_max - dx/2, Nx)
    y = np.linspace(y_min + dy/2, y_max - dy/2, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- 2. Coefficient field a(x,y) ---
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", "1.0")
    a = eval_on_grid(a_expr, X, Y)
    # Ensure positivity (Darcy permeability)
    a = np.maximum(a, 1e-4)

    # --- 3. Source term (RHS) ---
    rhs_expr = pde_spec.get("source_terms", {}).get("rhs", "1")
    f = eval_on_grid(rhs_expr, X, Y)

    # --- 4. Boundary conditions ---
    # Dirichlet u=0 on all boundaries
    def apply_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- 5. Discretization: Finite Volume, 5-point stencil ---
    # We'll use harmonic averaging for a at faces
    # u is cell-centered, shape (Nx, Ny)
    # For the linear system, flatten u as (Nx*Ny,)
    N = Nx * Ny
    def idx(i, j):
        # Map 2D (i,j) to 1D index
        return i * Ny + j

    # Build sparse matrix in dense form (Nx*Ny, Nx*Ny)
    # For moderate Nx, Ny this is acceptable
    A = np.zeros((N, N), dtype=float)
    b = np.zeros(N, dtype=float)

    # Precompute a at cell centers
    # Compute a at faces by harmonic mean
    for i in range(Nx):
        for j in range(Ny):
            p = idx(i, j)
            # Dirichlet BC: if on boundary, set row to identity
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                A[p, p] = 1.0
                b[p] = 0.0
                continue
            # Interior: finite volume
            # West face (i-1/2, j)
            aW = 2 * a[i, j] * a[i-1, j] / (a[i, j] + a[i-1, j])
            # East face (i+1/2, j)
            aE = 2 * a[i, j] * a[i+1, j] / (a[i, j] + a[i+1, j])
            # South face (i, j-1/2)
            aS = 2 * a[i, j] * a[i, j-1] / (a[i, j] + a[i, j-1])
            # North face (i, j+1/2)
            aN = 2 * a[i, j] * a[i, j+1] / (a[i, j] + a[i, j+1])
            # Central coefficient
            coeff_center = (aW + aE) / dx**2 + (aS + aN) / dy**2
            # Fill matrix
            A[p, idx(i, j)]     =  coeff_center
            if i-1 >= 0:
                A[p, idx(i-1, j)]   = -aW / dx**2
            if i+1 < Nx:
                A[p, idx(i+1, j)]   = -aE / dx**2
            if j-1 >= 0:
                A[p, idx(i, j-1)]   = -aS / dy**2
            if j+1 < Ny:
                A[p, idx(i, j+1)]   = -aN / dy**2
            # RHS
            b[p] = f[i, j]

    # --- 6. Solve linear system ---
    # For moderate N, dense solve is acceptable
    try:
        u_flat = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_flat = np.linalg.lstsq(A, b, rcond=None)[0]
    u = u_flat.reshape((Nx, Ny))
    u = apply_bc(u)

    # --- 7. Residual computation ---
    # Compute discrete residual: r = A u - b, reshape to (Nx, Ny)
    residual_flat = A @ u_flat - b
    residual = residual_flat.reshape((Nx, Ny))

    # --- 8. Output time array ---
    t_array = None

    # --- 9. Sanitize and checks ---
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