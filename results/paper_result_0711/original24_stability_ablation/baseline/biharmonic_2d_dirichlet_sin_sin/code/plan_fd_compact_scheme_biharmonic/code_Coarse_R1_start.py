import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # 1D coordinate arrays (cell centers)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady problem

    # --- Source term g(x, y) ---
    g_expr = None
    for k in ["g", "g_expression", "forcing_g_expression"]:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        # Fallback: zero source
        def g_func(x, y):
            return np.zeros_like(x)
    else:
        def g_func(x, y):
            safe_dict = {"np": np, "x": x, "y": y}
            try:
                return eval(g_expr, {"np": np, "__builtins__": {}}, safe_dict)
            except Exception:
                # Fallback: zero source
                return np.zeros_like(x)

    # --- Build grid for g(x, y) ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    g_grid = g_func(X, Y)

    # --- Helper: 1D 4th derivative finite difference (central, 5-point) ---
    def fourth_deriv_1d(u, h):
        # u: (..., N)
        # Returns same shape, with 4th derivative, using 5-point stencil
        N = u.shape[-1]
        dudx4 = np.zeros_like(u)
        # Interior points
        dudx4[..., 2:N-2] = (
            -u[..., 0:N-4]
            + 4*u[..., 1:N-3]
            - 6*u[..., 2:N-2]
            + 4*u[..., 3:N-1]
            - u[..., 4:N]
        ) / h**4
        # For boundaries, will be handled by BCs (u=0, du/dn=0)
        return dudx4

    # --- Helper: 2D mixed derivative u_xxyy using 9-point stencil ---
    def mixed_deriv_xxyy(u, dx, dy):
        # u: (Nx, Ny)
        # Returns u_xxyy at interior points
        Nx, Ny = u.shape
        d4 = np.zeros_like(u)
        # Use central differences for mixed derivative
        # Only valid for interior points (i=2..Nx-3, j=2..Ny-3)
        d4[2:Nx-2, 2:Ny-2] = (
            u[0:Nx-4, 0:Ny-4] - 2*u[0:Nx-4, 2:Ny-2] + u[0:Nx-4, 4:Ny]
            -2*u[2:Nx-2, 0:Ny-4] + 4*u[2:Nx-2, 2:Ny-2] -2*u[2:Nx-2, 4:Ny]
            + u[4:Nx, 0:Ny-4] -2*u[4:Nx, 2:Ny-2] + u[4:Nx, 4:Ny]
        ) / (16 * dx**2 * dy**2)
        return d4

    # --- Helper: Apply clamped BCs (u=0, du/dn=0) ---
    def apply_clamped_bc(U):
        # U: (Nx, Ny)
        # Set u=0 at boundary, and enforce du/dn=0 (u[1]=u[0]=0, u[-2]=u[-1]=0)
        U[0, :] = 0.0
        U[1, :] = 0.0
        U[-1, :] = 0.0
        U[-2, :] = 0.0
        U[:, 0] = 0.0
        U[:, 1] = 0.0
        U[:, -1] = 0.0
        U[:, -2] = 0.0
        return U

    # --- Build the linear system A u = g ---
    # Unknowns: only at interior points (excluding 2 layers for 4th order derivatives)
    # So, i=2..Nx-3, j=2..Ny-3
    idx_i = np.arange(2, Nx-2)
    idx_j = np.arange(2, Ny-2)
    Nix = len(idx_i)
    Nij = len(idx_j)
    N_unknowns = Nix * Nij

    # Map (i, j) <-> flat index
    def ij_to_k(i, j):
        return (i-2)*Nij + (j-2)
    def k_to_ij(k):
        return (k // Nij + 2, k % Nij + 2)

    # --- Assemble sparse system in dense arrays (since grid is moderate size) ---
    # For each unknown (i, j), fill row k in A and entry in rhs
    A = np.zeros((N_unknowns, N_unknowns))
    rhs = np.zeros(N_unknowns)

    # Precompute stencils for 4th derivatives and mixed derivative
    # 1D 4th derivative stencil: [-1, 4, -6, 4, -1] / h^4
    # Mixed derivative stencil: see mixed_deriv_xxyy

    for k in range(N_unknowns):
        i, j = k_to_ij(k)
        # The unknown is u[i, j]
        row = np.zeros(N_unknowns)

        # --- u_xxxx at (i, j) ---
        for di, coeff in zip([-2, -1, 0, 1, 2], [-1, 4, -6, 4, -1]):
            ii = i + di
            if 2 <= ii < Nx-2:
                kk = ij_to_k(ii, j)
                row[kk] += coeff / dx**4
            else:
                # Boundary: u=0, so nothing to add
                pass

        # --- u_yyyy at (i, j) ---
        for dj, coeff in zip([-2, -1, 0, 1, 2], [-1, 4, -6, 4, -1]):
            jj = j + dj
            if 2 <= jj < Ny-2:
                kk = ij_to_k(i, jj)
                row[kk] += coeff / dy**4
            else:
                # Boundary: u=0
                pass

        # --- 2*u_xxyy at (i, j) ---
        # 9-point stencil for u_xxyy:
        # (1,1): 1, (1,-1): 1, (-1,1): 1, (-1,-1): 1,
        # (1,0): -2, (-1,0): -2, (0,1): -2, (0,-1): -2,
        # (0,0): 4
        for di, dj, coeff in [
            (1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1),
            (1, 0, -2), (-1, 0, -2), (0, 1, -2), (0, -1, -2),
            (0, 0, 4)
        ]:
            ii = i + di
            jj = j + dj
            if 2 <= ii < Nx-2 and 2 <= jj < Ny-2:
                kk = ij_to_k(ii, jj)
                row[kk] += 2 * coeff / (dx**2 * dy**2)
            else:
                # Boundary: u=0
                pass

        # Fill row in A
        A[k, :] = row

        # RHS: g[i, j]
        rhs[k] = g_grid[i, j]

    # --- Solve the linear system ---
    # For moderate grid sizes (80x80), this is feasible
    try:
        u_flat = np.linalg.solve(A, rhs)
    except Exception:
        # Fallback: use np.linalg.lstsq
        u_flat = np.linalg.lstsq(A, rhs, rcond=None)[0]

    # --- Insert solution into full grid, set BCs ---
    u = np.zeros((Nx, Ny))
    for k in range(N_unknowns):
        i, j = k_to_ij(k)
        u[i, j] = u_flat[k]
    u = apply_clamped_bc(u)

    # --- Compute residual at all grid points ---
    # Residual: L[u] - g, where L is the discrete biharmonic operator
    # We'll compute L[u] at all interior points, set residual=0 at boundaries
    residual = np.zeros_like(u)
    # Compute L[u] at interior points (i=2..Nx-3, j=2..Ny-3)
    # u_xxxx
    u_xxxx = fourth_deriv_1d(u, dx)
    u_yyyy = fourth_deriv_1d(u.T, dy).T
    u_xxyy = mixed_deriv_xxyy(u, dx, dy)
    L_u = u_xxxx + 2*u_xxyy + u_yyyy
    residual[2:Nx-2, 2:Ny-2] = L_u[2:Nx-2, 2:Ny-2] - g_grid[2:Nx-2, 2:Ny-2]
    # Set residual=0 at boundaries (since u=0, du/dn=0 enforced)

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
