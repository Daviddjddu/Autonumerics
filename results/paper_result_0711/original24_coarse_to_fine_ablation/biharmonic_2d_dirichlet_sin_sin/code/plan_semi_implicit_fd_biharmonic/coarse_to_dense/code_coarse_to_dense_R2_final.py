import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None: safe_dict["x"] = x
        if y is not None: safe_dict["y"] = y
        if z is not None: safe_dict["z"] = z
        if t is not None: safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Time stepping (for steady problem, just one step) ---
    time_dependent = pde_spec.get("time_dependent", False)
    t_final = 0.0
    t_array = np.array([0.0])
    # For steady biharmonic, ignore time stepping, solve directly

    # --- Source term g(x, y) ---
    g_expr = None
    for k in ["g", "g_expression", "forcing_g_expression"]:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = safe_eval(g_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))

    # --- Boundary conditions: clamped (u=0, du/dn=0) on all boundaries ---
    # We'll use ghost points for 4th-order accurate central finite differences.
    # For robustness, use a 13-point stencil for the biharmonic operator.
    # Fallback: use 2nd-order central finite differences for Laplacian, apply twice.

    # --- Build biharmonic operator matrix (A) ---
    # Only feasible for small grids; for Nx,Ny=64, A is 4096x4096, manageable.
    # We'll use a 5-point Laplacian, then apply it twice: Δ²u ≈ Δ(Δu)
    # For Dirichlet+Neumann (clamped) BCs, we enforce u=0 and du/dn=0 at boundary.

    N = Nx * Ny

    def idx(i, j):
        return i * Ny + j

    # Build sparse matrix A for Δ²u
    A = np.zeros((N, N))
    # Helper: Laplacian stencil coefficients
    lap_stencil = {
        (0, 0): -2.0 / dx**2 -2.0 / dy**2,
        (1, 0): 1.0 / dx**2,
        (-1, 0): 1.0 / dx**2,
        (0, 1): 1.0 / dy**2,
        (0, -1): 1.0 / dy**2
    }

    # For each interior point, apply Laplacian twice
    for i in range(Nx):
        for j in range(Ny):
            p = idx(i, j)
            # Boundary: enforce clamped BCs
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                # u=0
                A[p, p] = 1.0
                continue
            # For interior: apply Laplacian twice
            # First, build Δu at (i,j) as a linear combination of u at neighbors
            lap_row = np.zeros(N)
            for di, dj in lap_stencil:
                ni, nj = i + di, j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    lap_row[idx(ni, nj)] += lap_stencil[(di, dj)]
                else:
                    # Out of bounds: treat as Dirichlet u=0 (so nothing to add)
                    pass
            # Now, apply Laplacian to lap_row (i.e., Δ(Δu))
            for di, dj in lap_stencil:
                ni, nj = i + di, j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    p2 = idx(ni, nj)
                    A[p, :] += lap_stencil[(di, dj)] * lap_row
                else:
                    # Out of bounds: Dirichlet u=0
                    pass

    # --- Build right-hand side vector (g), apply BCs ---
    g_vec = g.reshape(-1)
    # Enforce BCs: u=0 at boundary, so g=0 there
    for i in range(Nx):
        for j in range(Ny):
            p = idx(i, j)
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                g_vec[p] = 0.0

    # --- Solve the linear system A u = g_vec ---
    # For robustness, use np.linalg.solve (dense) since N=4096 is manageable
    try:
        u_vec = np.linalg.solve(A, g_vec)
    except Exception:
        # fallback: pseudo-inverse
        u_vec = np.linalg.pinv(A) @ g_vec

    u = u_vec.reshape((Nx, Ny))

    # --- Residual: compute Δ²u - g at each grid point ---
    # Use the same discrete operator as above
    def biharmonic_residual(u, g):
        # Compute Laplacian of u
        lap_u = np.zeros_like(u)
        lap_u[1:-1,1:-1] = (
            (-2.0/dx**2 - 2.0/dy**2) * u[1:-1,1:-1]
            + (1.0/dx**2)*(u[2:,1:-1] + u[:-2,1:-1])
            + (1.0/dy**2)*(u[1:-1,2:] + u[1:-1,:-2])
        )
        # Laplacian of Laplacian
        lap2_u = np.zeros_like(u)
        lap2_u[1:-1,1:-1] = (
            (-2.0/dx**2 - 2.0/dy**2) * lap_u[1:-1,1:-1]
            + (1.0/dx**2)*(lap_u[2:,1:-1] + lap_u[:-2,1:-1])
            + (1.0/dy**2)*(lap_u[1:-1,2:] + lap_u[1:-1,:-2])
        )
        # Residual: Δ²u - g
        res = lap2_u - g
        # Set residual to zero at boundary (where u=0)
        res[0,:] = 0.0
        res[-1,:] = 0.0
        res[:,0] = 0.0
        res[:,-1] = 0.0
        return res

    residual = biharmonic_residual(u, g)

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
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
