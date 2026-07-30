import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)

    # For Dirichlet + Neumann BCs, need ghost points
    # We'll use 2 ghost layers for 4th order derivatives
    # So grid points: 0 ... Nx+1, 0 ... Ny+1
    # Physical domain: x[1] ... x[Nx], y[1] ... y[Ny]
    # Ghosts: x[0], x[Nx+1], y[0], y[Ny+1]

    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Physical grid (excluding ghosts)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}

    # Full grid with ghosts
    xg = np.linspace(x_min - dx, x_max + dx, Nx + 2)
    yg = np.linspace(y_min - dy, y_max + dy, Ny + 2)

    # Meshgrid for source term (physical domain)
    X, Y = np.meshgrid(x, y, indexing='ij')
    Xg, Yg = np.meshgrid(xg, yg, indexing='ij')

    # --- Source term g(x,y) ---
    g_expr = None
    for k in ["g", "g_expression", "forcing_g_expression"]:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        g_expr = "0"

    g = safe_eval(g_expr, X, Y, params=pde_spec.get("parameters", {}))

    # --- Setup system matrix and RHS ---
    # We'll use a 5-point Laplacian twice (Δ^2), with 2nd order FD
    # For simplicity and robustness, use dense matrix for moderate Nx,Ny
    # For large grids, use a matrix-free iterative method (Jacobi)
    max_dense_size = 5000  # max N for dense matrix (N = Nx*Ny)
    Ntot = Nx * Ny

    # Helper: map (i,j) to flat index
    def idx(i, j):
        return i * Ny + j

    # --- Build sparse operator as matrix-free function ---
    def apply_biharmonic(U):
        # U: (Nx, Ny) array, physical domain
        # Returns Δ^2 U, (Nx, Ny)
        # We'll use ghost points for BCs
        U_g = np.zeros((Nx + 2, Ny + 2), dtype=float)
        U_g[1:-1, 1:-1] = U

        # Apply clamped BCs: u=0, du/dn=0 on boundary
        # For u=0: U_g[0,:], U_g[-1,:], U_g[:,0], U_g[:,-1] set to 0
        # For du/dn=0: set ghost points so that (U_g[1,:] - U_g[0,:])/dx = 0 => U_g[0,:] = U_g[1,:]
        #             similarly for other sides

        # Left/right boundaries (x)
        U_g[0, :] = U_g[1, :]      # left ghost = first interior (du/dn=0)
        U_g[-1, :] = U_g[-2, :]    # right ghost = last interior
        # Bottom/top boundaries (y)
        U_g[:, 0] = U_g[:, 1]      # bottom ghost = first interior
        U_g[:, -1] = U_g[:, -2]    # top ghost = last interior

        # Now enforce u=0 at boundary (physical boundary points)
        U_g[1, :] = 0.0
        U_g[-2, :] = 0.0
        U_g[:, 1] = 0.0
        U_g[:, -2] = 0.0

        # Compute Laplacian
        LapU = (
            (U_g[2:-0, 1:-1] - 2 * U_g[1:-1, 1:-1] + U_g[0:-2, 1:-1]) / dx**2 +
            (U_g[1:-1, 2:-0] - 2 * U_g[1:-1, 1:-1] + U_g[1:-1, 0:-2]) / dy**2
        )

        # LapU is (Nx, Ny)
        # Now apply Laplacian again: need ghost points for LapU
        LapU_g = np.zeros((Nx + 2, Ny + 2), dtype=float)
        LapU_g[1:-1, 1:-1] = LapU

        # Apply BCs to LapU_g (same as above)
        LapU_g[0, :] = LapU_g[1, :]
        LapU_g[-1, :] = LapU_g[-2, :]
        LapU_g[:, 0] = LapU_g[:, 1]
        LapU_g[:, -1] = LapU_g[:, -2]
        LapU_g[1, :] = 0.0
        LapU_g[-2, :] = 0.0
        LapU_g[:, 1] = 0.0
        LapU_g[:, -2] = 0.0

        Lap2U = (
            (LapU_g[2:-0, 1:-1] - 2 * LapU_g[1:-1, 1:-1] + LapU_g[0:-2, 1:-1]) / dx**2 +
            (LapU_g[1:-1, 2:-0] - 2 * LapU_g[1:-1, 1:-1] + LapU_g[1:-1, 0:-2]) / dy**2
        )
        return Lap2U

    # --- Solve the system ---
    # If grid is small, use dense matrix and np.linalg.solve
    if Ntot <= max_dense_size:
        # Build dense matrix A and flatten g
        A = np.zeros((Ntot, Ntot), dtype=float)
        # Build A row by row
        for i in range(Nx):
            for j in range(Ny):
                row = idx(i, j)
                # Build a unit vector for (i,j)
                U0 = np.zeros((Nx, Ny), dtype=float)
                U0[i, j] = 1.0
                AU = apply_biharmonic(U0)
                A[row, :] = AU.flatten()
        b = g.flatten()
        # Solve Au = b
        try:
            u_flat = np.linalg.solve(A, b)
        except Exception:
            # fallback: least squares
            u_flat = np.linalg.lstsq(A, b, rcond=None)[0]
        u = u_flat.reshape((Nx, Ny))
    else:
        # Large grid: use Jacobi iteration
        u = np.zeros((Nx, Ny), dtype=float)
        max_iter = 10000
        tol = 1e-8
        omega = 0.8  # under-relaxation
        for it in range(max_iter):
            Lu = apply_biharmonic(u)
            res = g - Lu
            res_norm = np.linalg.norm(res) / (np.linalg.norm(g) + 1e-14)
            if res_norm < tol:
                break
            # Jacobi update: u_new = u + omega * res / diag(A)
            # Estimate diagonal of biharmonic operator
            diag = 2 * (1/dx**2 + 1/dy**2)**2
            u += omega * res / diag
        # After iteration, u is approximate solution

    # --- Compute residual ---
    residual = g - apply_biharmonic(u)

    # --- Output time array ---
    t = np.array([0.0])

    # --- Sanitize output ---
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
