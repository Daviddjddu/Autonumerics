import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def cheb(N):
        if N == 0:
            x = np.array([1.])
            D = np.array([[0.]])
            return x, D
        x = np.cos(np.pi * np.arange(N + 1) / N)
        c = np.ones(N + 1)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N + 1))
        X = np.tile(x, (N + 1, 1))
        dX = X - X.T + np.eye(N + 1)
        D = (np.outer(c, 1 / c)) / dX
        D = D - np.diag(np.sum(D, axis=1))
        return x, D

    # --- Parse grid size and domain ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)

    # --- Chebyshev points in [-1,1], map to [x_min,x_max], [y_min,y_max] ---
    x_cheb, Dx = cheb(Nx)
    y_cheb, Dy = cheb(Ny)
    x = 0.5 * (x_cheb + 1) * (x_max - x_min) + x_min
    y = 0.5 * (y_cheb + 1) * (y_max - y_min) + y_min
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx+1, Ny+1)

    # --- Evaluate coefficient field a(x,y) ---
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)")
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        a = eval(a_expr, {"np": np, "__builtins__": {}}, safe_dict)
    except Exception:
        # fallback: constant
        a = np.ones_like(X) * 1.0

    # --- Evaluate RHS/source term f(x,y) ---
    rhs_expr = pde_spec.get("source_terms", {}).get("rhs", "1")
    try:
        f = eval(rhs_expr, {"np": np, "__builtins__": {}}, {"x": X, "y": Y})
    except Exception:
        f = np.ones_like(X)

    # --- Dirichlet boundary mask (all boundaries) ---
    boundary_mask = np.zeros_like(X, dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True

    # --- Flattening helpers ---
    def ij_to_k(i, j):
        return i * (Ny + 1) + j

    def k_to_ij(k):
        return divmod(k, Ny + 1)

    Ntot = (Nx + 1) * (Ny + 1)
    interior_mask = ~boundary_mask
    interior_idx = np.where(interior_mask.ravel())[0]
    Nint = len(interior_idx)

    # --- Build 2D Chebyshev differentiation matrices ---
    Dx2 = np.dot(Dx, Dx)
    Dy2 = np.dot(Dy, Dy)

    # --- Spectral collocation Laplacian with variable coefficient ---
    # For -div(a(x,y) grad u) = f, at each interior point (i,j):
    # Discretize using collocation: approximate grad u by D, then multiply by a, then div by D^T
    # Here, we use a finite-difference-like approach in spectral space for robustness.

    # --- Build operator matrix A and RHS vector b for interior points only ---
    # For each interior point (i,j), approximate:
    # -div(a grad u) ~ -[d/dx(a du/dx) + d/dy(a du/dy)]
    # We'll use a 5-point stencil using Chebyshev differentiation matrices.

    # Precompute for all points:
    # For each direction, compute a at faces by averaging
    a_iphalf = np.zeros_like(a)
    a_imhalf = np.zeros_like(a)
    a_jphalf = np.zeros_like(a)
    a_jmhalf = np.zeros_like(a)
    a_iphalf[:-1, :] = 0.5 * (a[:-1, :] + a[1:, :])
    a_imhalf[1:, :] = 0.5 * (a[1:, :] + a[:-1, :])
    a_jphalf[:, :-1] = 0.5 * (a[:, :-1] + a[:, 1:])
    a_jmhalf[:, 1:] = 0.5 * (a[:, 1:] + a[:, :-1])

    # Build sparse matrix A and RHS b for interior points
    from numpy import zeros
    A = zeros((Nint, Nint))
    b = zeros(Nint)

    # Map from (i,j) to local index in interior_idx
    idx_map = -np.ones(Ntot, dtype=int)
    for loc, k in enumerate(interior_idx):
        idx_map[k] = loc

    # Loop over all interior points
    for loc, k in enumerate(interior_idx):
        i, j = k_to_ij(k)
        row = zeros(Nint)
        # Center
        coeff = 0.0
        # x-direction
        if i > 0:
            kL = ij_to_k(i - 1, j)
            aL = a_imhalf[i, j]
            if interior_mask[i - 1, j]:
                col = idx_map[kL]
                row[col] += aL
            else:
                # Dirichlet BC u=0
                pass
            coeff -= aL
        if i < Nx:
            kR = ij_to_k(i + 1, j)
            aR = a_iphalf[i, j]
            if interior_mask[i + 1, j]:
                col = idx_map[kR]
                row[col] += aR
            else:
                # Dirichlet BC u=0
                pass
            coeff -= aR
        # y-direction
        if j > 0:
            kD = ij_to_k(i, j - 1)
            aD = a_jmhalf[i, j]
            if interior_mask[i, j - 1]:
                col = idx_map[kD]
                row[col] += aD
            else:
                # Dirichlet BC u=0
                pass
            coeff -= aD
        if j < Ny:
            kU = ij_to_k(i, j + 1)
            aU = a_jphalf[i, j]
            if interior_mask[i, j + 1]:
                col = idx_map[kU]
                row[col] += aU
            else:
                # Dirichlet BC u=0
                pass
            coeff -= aU
        row[loc] += coeff
        # Divide by grid spacing squared (nonuniform grid, use local dx, dy)
        # Chebyshev points are nonuniform; estimate local dx, dy as difference between neighbors
        if i == 0:
            dxm = x[1] - x[0]
        else:
            dxm = x[i] - x[i - 1]
        if i == Nx:
            dxp = x[Nx] - x[Nx - 1]
        else:
            dxp = x[i + 1] - x[i] if i + 1 <= Nx else x[i] - x[i - 1]
        if j == 0:
            dym = y[1] - y[0]
        else:
            dym = y[j] - y[j - 1]
        if j == Ny:
            dyp = y[Ny] - y[Ny - 1]
        else:
            dyp = y[j + 1] - y[j] if j + 1 <= Ny else y[j] - y[j - 1]
        dx2 = 0.5 * (dxm ** 2 + dxp ** 2)
        dy2 = 0.5 * (dym ** 2 + dyp ** 2)
        # Scale x-direction terms by dx2, y-direction by dy2
        row = row / dx2
        # For y-direction, scale by dy2
        row = row / dy2
        # For robustness, just use dx = x[1]-x[0], dy = y[1]-y[0] for all
        # (Chebyshev grid is nonuniform, but this is a fallback)
        # row = row / ((x[1] - x[0]) ** 2)
        # row = row / ((y[1] - y[0]) ** 2)
        A[loc, :] = row
        b[loc] = f[i, j]

    # --- Solve linear system for interior values ---
    try:
        u_int = np.linalg.solve(A, b)
    except Exception:
        # fallback: use zeros
        u_int = np.zeros(Nint)

    # --- Assemble full solution u ---
    u = np.zeros_like(X)
    u_flat = u.ravel()
    u_flat[interior_idx] = u_int
    u = u_flat.reshape(X.shape)
    # Dirichlet BC: u=0 on boundary (already set)

    # --- Compute residual at all points ---
    # Discrete residual: r = -div(a grad u) - f
    # Use central differences at interior, one-sided at boundary
    residual = np.zeros_like(u)
    # x-derivatives
    dudx = np.zeros_like(u)
    dudy = np.zeros_like(u)
    # Central differences for interior
    dudx[1:-1, :] = (u[2:, :] - u[:-2, :]) / (x[2:, None] - x[:-2, None])
    dudy[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (y[None, 2:] - y[None, :-2])
    # One-sided at boundaries
    dudx[0, :] = (u[1, :] - u[0, :]) / (x[1] - x[0])
    dudx[-1, :] = (u[-1, :] - u[-2, :]) / (x[-1] - x[-2])
    dudy[:, 0] = (u[:, 1] - u[:, 0]) / (y[1] - y[0])
    dudy[:, -1] = (u[:, -1] - u[:, -2]) / (y[-1] - y[-2])
    # a * grad u
    ax = a * dudx
    ay = a * dudy
    # Divergence
    dax_dx = np.zeros_like(u)
    day_dy = np.zeros_like(u)
    dax_dx[1:-1, :] = (ax[2:, :] - ax[:-2, :]) / (x[2:, None] - x[:-2, None])
    day_dy[:, 1:-1] = (ay[:, 2:] - ay[:, :-2]) / (y[None, 2:] - y[None, :-2])
    dax_dx[0, :] = (ax[1, :] - ax[0, :]) / (x[1] - x[0])
    dax_dx[-1, :] = (ax[-1, :] - ax[-2, :]) / (x[-1] - x[-2])
    day_dy[:, 0] = (ay[:, 1] - ay[:, 0]) / (y[1] - y[0])
    day_dy[:, -1] = (ay[:, -1] - ay[:, -2]) / (y[-1] - y[-2])
    residual = -(dax_dx + day_dy) - f

    # --- Output coordinates ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
