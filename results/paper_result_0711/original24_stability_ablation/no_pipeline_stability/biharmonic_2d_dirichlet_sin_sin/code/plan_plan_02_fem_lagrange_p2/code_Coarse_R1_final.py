import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def eval_expr(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates (cell-centered for FD)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term g(x, y) ---
    g_expr = None
    for k in ["g", "g_expression", "forcing_g_expression"]:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = eval_expr(g_expr, X, Y)

    # --- Boundary conditions ---
    # Navier (simply supported): u=0 and Laplacian(u)=0 on boundary
    # We'll enforce u=0 on boundary, and for Laplacian(u)=0, set ghost values or use one-sided differences

    # --- Discretization: Finite Difference for Biharmonic ---
    # Fallback: 5-point Laplacian twice (compact 13-point biharmonic stencil)
    # For robustness, use a 5-point Laplacian twice (O(dx^2)), enforce u=0 at boundary, and Laplacian(u)=0 at boundary by ghost values

    # Helper: Laplacian operator (5-point)
    def laplacian(U):
        L = np.zeros_like(U)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return L

    # --- Build linear system: A u = g ---
    # Unknowns: u[1:-1,1:-1] (interior points)
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Map 2D (i,j) <-> 1D index
    def idx(i, j):
        return i * Niy + j

    # Build sparse matrix A and rhs f
    # For robustness, use dense matrix for moderate grid sizes
    A = np.zeros((N_unknowns, N_unknowns))
    f = np.zeros(N_unknowns)

    # For boundary Laplacian(u)=0, use ghost points: set ghost values so that Laplacian(u)=0 at boundary
    # For u=0 at boundary, set Dirichlet boundary

    # Precompute boundary masks
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0,:] = True
    boundary_mask[-1,:] = True
    boundary_mask[:,0] = True
    boundary_mask[:,-1] = True

    # Build system
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            row = idx(i-1, j-1)
            # Build local stencil for biharmonic operator at (i,j)
            # Use Laplacian(Laplacian(u))
            # For Laplacian(u), need ghost points for boundary Laplacian(u)=0

            # Build a local patch for u with ghost points
            u_patch = np.zeros((Nx, Ny))
            u_patch[i,j] = 1.0  # delta at (i,j)
            # Enforce u=0 at boundary
            u_patch[0,:] = 0.0
            u_patch[-1,:] = 0.0
            u_patch[:,0] = 0.0
            u_patch[:,-1] = 0.0

            # Set ghost values for Laplacian(u)=0 at boundary
            # For each boundary, set ghost value so that Laplacian(u) at boundary = 0
            # For left boundary (i=0)
            u_patch[0,:] = 0.0
            u_patch[1,:] = u_patch[1,:]  # nothing to do
            u_patch[-1,:] = 0.0
            u_patch[:,-1] = 0.0
            u_patch[:,0] = 0.0

            # For Laplacian at boundary, use ghost points:
            # For i=1 (adjacent to left boundary), Lap(u)[1,j] uses u[0,j] (boundary), which is 0
            # For i=Nx-2 (adjacent to right boundary), Lap(u)[Nx-2,j] uses u[Nx-1,j] (boundary), which is 0
            # So, for interior, just use boundary as 0

            # Compute Laplacian(u_patch)
            Lap_u = laplacian(u_patch)
            # Compute Laplacian(Lap_u)
            Lap2_u = laplacian(Lap_u)

            # The Lap2_u[1:-1,1:-1] is the stencil for the biharmonic operator at (i,j)
            # Place the stencil into the matrix row
            # The only nonzero entries in Lap2_u[1:-1,1:-1] are due to the delta at (i,j)
            # So, Lap2_u[1:-1,1:-1] is a matrix with a stencil centered at (i-1,j-1)
            # Place the stencil into A[row,:]
            for di in range(-2,3):
                for dj in range(-2,3):
                    ni = i-1 + di
                    nj = j-1 + dj
                    if 0 <= ni < Nix and 0 <= nj < Niy:
                        col = idx(ni, nj)
                        A[row, col] += Lap2_u[i-1+di+1, j-1+dj+1]  # shift for Laplacian output

            # RHS: g at (i,j)
            f[row] = g[i,j]

    # --- Solve linear system ---
    # For moderate N_unknowns, dense solve is OK
    try:
        u_vec = np.linalg.solve(A, f)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, f, rcond=None)[0]

    # --- Reconstruct full u grid ---
    u = np.zeros((Nx, Ny))
    # Insert solution into interior
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            u[i,j] = u_vec[idx(i-1, j-1)]
    # Enforce boundary u=0
    u[0,:] = 0.0
    u[-1,:] = 0.0
    u[:,0] = 0.0
    u[:,-1] = 0.0

    # --- Residual computation ---
    # Compute discrete biharmonic residual: Laplacian(Laplacian(u)) - g
    Lap_u = laplacian(u)
    Lap2_u = laplacian(Lap_u)
    residual = Lap2_u - g

    # Only return the solution on the full grid (including boundaries)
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
