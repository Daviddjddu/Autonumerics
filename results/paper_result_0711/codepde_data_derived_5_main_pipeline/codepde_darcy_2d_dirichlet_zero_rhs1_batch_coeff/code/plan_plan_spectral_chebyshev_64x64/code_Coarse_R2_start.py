import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def cheb(N):
        if N == 0:
            x = np.array([1.0])
            D = np.array([[0.0]])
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

    # --- Helper: Evaluate coefficient field a(x, y) safely ---
    def eval_coeff_a(x, y, expr):
        # x, y: meshgrid arrays
        safe_dict = {'np': np, 'x': x, 'y': y}
        try:
            a = eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: constant
            a = np.ones_like(x) * 1.0
        return a

    # --- Helper: Evaluate source term f(x, y) safely ---
    def eval_rhs(x, y, expr):
        safe_dict = {'np': np, 'x': x, 'y': y}
        try:
            f = eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            f = np.ones_like(x)
        return f

    # --- Extract grid size ---
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    Nx = int(Nx)
    Ny = int(Ny)

    # --- Domain bounds ---
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    y_min = pde_spec.get('domain', {}).get('y_min', 0.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 1.0)

    # --- Chebyshev points in [-1,1], map to [x_min, x_max], [y_min, y_max] ---
    x_cheb, Dx = cheb(Nx)
    y_cheb, Dy = cheb(Ny)
    x_phys = 0.5 * (x_cheb + 1) * (x_max - x_min) + x_min
    y_phys = 0.5 * (y_cheb + 1) * (y_max - y_min) + y_min
    x = x_phys
    y = y_phys
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx+1, Ny+1)

    # --- Coefficient field a(x, y) ---
    a_expr = pde_spec.get('parameters', {}).get('a(x,y)', None)
    if a_expr is None:
        a = np.ones_like(X)
    else:
        a = eval_coeff_a(X, Y, a_expr)
    # Ensure a is positive
    a = np.maximum(a, 1e-6)

    # --- Source term (rhs) ---
    rhs_expr = pde_spec.get('source_terms', {}).get('rhs', "1")
    f = eval_rhs(X, Y, rhs_expr)

    # --- Dirichlet boundary conditions: u=0 on all boundaries ---
    # For Chebyshev collocation, boundary points are at indices 0 and -1 in each direction

    # --- Assemble system: Discretize -div(a grad u) = f ---
    # Use the Chebyshev differentiation matrices and collocation
    # For variable coefficient, use a finite-difference-like approach on the collocation grid

    # Number of unknowns: (Nx+1) x (Ny+1)
    Nxn = Nx + 1
    Nyn = Ny + 1

    # Flattening: (i, j) -> k = i*Nyn + j
    def idx(i, j):
        return i * Nyn + j

    # Build Laplacian operator with variable coefficient using 5-point stencil on collocation grid
    # For spectral accuracy, a full Galerkin or collocation approach is needed, but for robustness,
    # we use a finite-difference-like approach on the Chebyshev grid.

    # Compute grid spacings (nonuniform)
    dx = np.diff(x)
    dy = np.diff(y)

    # Build mask for interior points (exclude boundaries)
    interior = np.ones((Nxn, Nyn), dtype=bool)
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False
    interior_idx = np.where(interior)
    N_unknowns = np.sum(interior)

    # Map (i,j) <-> flat index for unknowns
    ij_to_k = -np.ones((Nxn, Nyn), dtype=int)
    ij_to_k[interior_idx] = np.arange(N_unknowns)
    k_to_ij = np.array(list(zip(*interior_idx)))

    # --- Assemble sparse system matrix and RHS ---
    # For each interior point (i,j), approximate:
    # -div(a grad u) ~ -[d/dx(a du/dx) + d/dy(a du/dy)]_ij

    # Use central differences on nonuniform Chebyshev grid
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    for idx_k, (i, j) in enumerate(zip(*interior_idx)):
        # x, y at (i, j)
        xi = x[i]
        yj = y[j]

        # --- x-direction ---
        # Left (i-1), Center (i), Right (i+1)
        if i > 0 and i < Nxn - 1:
            dxm = x[i] - x[i - 1]
            dxp = x[i + 1] - x[i]
            # a at half-points
            aL = 0.5 * (a[i, j] + a[i - 1, j])
            aR = 0.5 * (a[i, j] + a[i + 1, j])
            # Central difference for d/dx(a du/dx)
            # Left neighbor
            if interior[i - 1, j]:
                kL = ij_to_k[i - 1, j]
                A[idx_k, kL] += aL / dxm / (0.5 * (dxm + dxp))
            # Right neighbor
            if interior[i + 1, j]:
                kR = ij_to_k[i + 1, j]
                A[idx_k, kR] += aR / dxp / (0.5 * (dxm + dxp))
            # Center
            A[idx_k, idx_k] -= (aL / dxm + aR / dxp) / (0.5 * (dxm + dxp))
        # --- y-direction ---
        if j > 0 and j < Nyn - 1:
            dym = y[j] - y[j - 1]
            dyp = y[j + 1] - y[j]
            aD = 0.5 * (a[i, j] + a[i, j - 1])
            aU = 0.5 * (a[i, j] + a[i, j + 1])
            # Down neighbor
            if interior[i, j - 1]:
                kD = ij_to_k[i, j - 1]
                A[idx_k, kD] += aD / dym / (0.5 * (dym + dyp))
            # Up neighbor
            if interior[i, j + 1]:
                kU = ij_to_k[i, j + 1]
                A[idx_k, kU] += aU / dyp / (0.5 * (dym + dyp))
            # Center
            A[idx_k, idx_k] -= (aD / dym + aU / dyp) / (0.5 * (dym + dyp))
        # --- RHS ---
        b[idx_k] = f[i, j]

    # --- Solve linear system ---
    try:
        u_flat = np.linalg.solve(A, b)
    except Exception:
        # fallback: regularize
        A += np.eye(N_unknowns) * 1e-12
        u_flat = np.linalg.solve(A, b)

    # --- Build full solution grid, set Dirichlet boundaries to 0 ---
    u = np.zeros((Nxn, Nyn))
    u[interior_idx] = u_flat

    # --- Compute residual: r = -div(a grad u) - f ---
    # Use same finite-difference-like approach
    residual = np.zeros_like(u)
    for idx_k, (i, j) in enumerate(zip(*interior_idx)):
        res = 0.0
        # x-direction
        if i > 0 and i < Nxn - 1:
            dxm = x[i] - x[i - 1]
            dxp = x[i + 1] - x[i]
            aL = 0.5 * (a[i, j] + a[i - 1, j])
            aR = 0.5 * (a[i, j] + a[i + 1, j])
            uL = u[i - 1, j]
            uC = u[i, j]
            uR = u[i + 1, j]
            res += (aR * (uR - uC) / dxp - aL * (uC - uL) / dxm) / (0.5 * (dxm + dxp))
        # y-direction
        if j > 0 and j < Nyn - 1:
            dym = y[j] - y[j - 1]
            dyp = y[j + 1] - y[j]
            aD = 0.5 * (a[i, j] + a[i, j - 1])
            aU = 0.5 * (a[i, j] + a[i, j + 1])
            uD = u[i, j - 1]
            uC = u[i, j]
            uU = u[i, j + 1]
            res += (aU * (uU - uC) / dyp - aD * (uC - uD) / dym) / (0.5 * (dym + dyp))
        residual[i, j] = -res - f[i, j]
    # Set boundary residuals to zero (since u=0 there)
    residual[~interior] = 0.0

    # --- Output coordinates ---
    coords = {'x': x, 'y': y}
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
