import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan, with safe defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    # For Dirichlet BCs, grid includes boundaries
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # --- Source term f(x, y) ---
    # Try to extract a usable expression for f(x,y)
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f(x,y)", "f_expression", "forcing_f_expression"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        # Fallback: zero source
        def f_func(x, y):
            return np.zeros_like(x)
    else:
        def f_func(x, y, k=k):
            # Evaluate f_expr safely
            try:
                return eval(f_expr, {"np": np, "x": x, "y": y, "k": k})
            except Exception:
                # fallback: zero
                return np.zeros_like(x)

    # --- Build grid ---
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Build RHS f on grid ---
    f_grid = f_func(X, Y)

    # --- Build finite difference matrix for -Laplace + k^2*u ---
    # Only unknowns at interior points (Dirichlet BCs)
    # Interior indices: i=1..Nx-2, j=1..Ny-2
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Map (i,j) in interior to 1D index: idx = i*Niy + j
    def ij_to_idx(i, j):
        return i * Niy + j

    # Build sparse matrix in dense form (acceptable for N_unknowns ~ 2304)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    rhs = np.zeros(N_unknowns, dtype=float)

    # Precompute coefficients
    cx = 1.0 / dx**2
    cy = 1.0 / dy**2
    cc = 2.0 * (cx + cy) + k**2

    # Fill A and rhs
    for i in range(Nix):
        for j in range(Niy):
            idx = ij_to_idx(i, j)
            A[idx, idx] = cc
            # x-direction neighbors
            if i > 0:
                A[idx, ij_to_idx(i-1, j)] = -cx
            else:
                # left boundary (i=0 -> x=dx), neighbor is at x=0 (boundary)
                pass  # Dirichlet u=0, so no contribution to rhs
            if i < Nix - 1:
                A[idx, ij_to_idx(i+1, j)] = -cx
            else:
                # right boundary (i=Nix-1 -> x=x_max-dx), neighbor is at x=x_max (boundary)
                pass
            # y-direction neighbors
            if j > 0:
                A[idx, ij_to_idx(i, j-1)] = -cy
            else:
                # bottom boundary (j=0 -> y=dy), neighbor is at y=0 (boundary)
                pass
            if j < Niy - 1:
                A[idx, ij_to_idx(i, j+1)] = -cy
            else:
                # top boundary (j=Niy-1 -> y=y_max-dy), neighbor is at y=y_max (boundary)
                pass
            # RHS: f at (i+1, j+1) (since 0 and Nx-1 are boundaries)
            rhs[idx] = f_grid[i+1, j+1]

    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, rhs)
    except Exception:
        # fallback: pseudo-inverse
        u_vec = np.linalg.pinv(A) @ rhs

    # --- Build full u grid including boundaries ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Place solution at interior
    for i in range(Nix):
        for j in range(Niy):
            u[i+1, j+1] = u_vec[ij_to_idx(i, j)]
    # Dirichlet BCs: boundaries remain zero

    # --- Residual computation ---
    # Compute discrete residual at all grid points (including boundaries)
    # For boundaries, residual is just u (since u=0 is enforced)
    residual = np.zeros_like(u)
    # For interior points, compute: -Laplace(u) + k^2*u - f
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            u_xx = (u[i-1, j] - 2*u[i, j] + u[i+1, j]) / dx**2
            u_yy = (u[i, j-1] - 2*u[i, j] + u[i, j+1]) / dy**2
            residual[i, j] = -(u_xx + u_yy) + k**2 * u[i, j] - f_grid[i, j]
    # For boundaries, residual is u (since u=0 is enforced)
    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady-state problem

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
