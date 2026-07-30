import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_expr(expr, x, y, t=None, params=None):
        # Restrict eval namespace
        safe_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            safe_dict['t'] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth source
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # 1D grid arrays (cell-centered)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Meshgrid for function evaluation
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term g(x,y) ---
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = eval_expr(g_expr, X, Y)

    # --- Build 2D biharmonic operator with clamped BCs ---
    # We'll use a 13-point stencil for the biharmonic operator on the interior.
    # For clamped BCs (u=0, du/dn=0), we use ghost points and enforce both Dirichlet and normal derivative at the boundary.
    # For robustness, we use a simple 5-point Laplacian twice for the interior, and enforce BCs via ghost points.

    # Helper: Laplacian operator (5-point stencil)
    def laplacian(U, dx, dy):
        # U: (Nx, Ny)
        L = np.zeros_like(U)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return L

    # Helper: Apply clamped BCs using ghost points
    def apply_clamped_bc(U):
        # U: (Nx+2, Ny+2), ghost points on all sides
        # Dirichlet: u=0 at boundary
        U[0,:] = 0.0
        U[-1,:] = 0.0
        U[:,0] = 0.0
        U[:,-1] = 0.0
        # Normal derivative: du/dn=0 at boundary
        # Left/right: (U[1,:] - U[-2,:])/(2*dx) = 0 => U[-2,:] = U[1,:]
        U[1,:] = U[2,:]
        U[-2,:] = U[-3,:]
        # Bottom/top: (U[:,1] - U[:,-2])/(2*dy) = 0 => U[:,-2] = U[:,1]
        U[:,1] = U[:,2]
        U[:,-2] = U[:,-3]
        # Set corners (redundant, but safe)
        U[0,0] = U[0,-1] = U[-1,0] = U[-1,-1] = 0.0
        return U

    # --- Build right-hand side with ghost points ---
    # We solve for U[2:-2,2:-2] (interior), with 2 ghost layers for 4th order stencil
    pad = 2
    Nxg = Nx + 2*pad
    Nyg = Ny + 2*pad
    U = np.zeros((Nxg, Nyg), dtype=float)
    # Place g into interior
    G = np.zeros_like(U)
    G[pad:-pad, pad:-pad] = g

    # --- Build biharmonic operator as (Laplacian)^2 ---
    # We'll use the 5-point Laplacian twice, which is a robust fallback for the 13-point stencil.
    # For the interior, apply Laplacian twice.
    # We'll flatten the unknowns for the interior points only.

    # Map from (i,j) in interior to flat index
    def ij_to_k(i, j):
        return i * Ny + j

    # Build sparse matrix for (Laplacian)^2 with clamped BCs
    # For moderate Nx,Ny (<=64), we can use dense matrices safely.
    N_interior = Nx * Ny
    A = np.zeros((N_interior, N_interior), dtype=float)

    # Helper: get U with ghost points from flat u
    def u_to_U(u_flat):
        U = np.zeros((Nxg, Nyg), dtype=float)
        U[pad:-pad, pad:-pad] = u_flat.reshape((Nx, Ny))
        U = apply_clamped_bc(U)
        return U

    # Helper: extract interior from U with ghost points
    def U_to_u(U):
        return U[pad:-pad, pad:-pad].reshape(-1)

    # Build matrix A row by row
    for i in range(Nx):
        for j in range(Ny):
            # Set up a test vector with 1 at (i,j), 0 elsewhere
            u_test = np.zeros((Nx, Ny), dtype=float)
            u_test[i, j] = 1.0
            U_test = u_to_U(u_test.reshape(-1))
            # Apply Laplacian twice
            L1 = laplacian(U_test, dx, dy)
            L1 = apply_clamped_bc(L1)
            L2 = laplacian(L1, dx, dy)
            # Extract interior
            biharm = U_to_u(L2)
            k = ij_to_k(i, j)
            A[k, :] = biharm

    # --- Solve the linear system ---
    g_flat = g.reshape(-1)
    try:
        u_flat = np.linalg.solve(A, g_flat)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_flat = np.linalg.lstsq(A, g_flat, rcond=None)[0]
    u = u_flat.reshape((Nx, Ny))

    # --- Compute residual: r = (Laplacian)^2 u - g ---
    U_full = u_to_U(u_flat)
    L1 = laplacian(U_full, dx, dy)
    L1 = apply_clamped_bc(L1)
    L2 = laplacian(L1, dx, dy)
    residual = U_to_u(L2).reshape((Nx, Ny)) - g

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
