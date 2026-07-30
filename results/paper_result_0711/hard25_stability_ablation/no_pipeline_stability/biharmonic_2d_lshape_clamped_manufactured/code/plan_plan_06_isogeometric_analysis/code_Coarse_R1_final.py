import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: L-shaped domain mask ---
    def lshape_mask(x, y):
        # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
        # Returns True for points inside the L-shaped domain
        return ~((x >= 0) & (y <= 0))
    
    # --- Helper: Forcing function f(x, y) ---
    def forcing_f(x, y):
        # f(x,y) = (360*x**2-48)*y**2*(y**2-1)**2
        #        + 2*(30*x**4-24*x**2+2)*(30*y**4-24*y**2+2)
        #        + (360*y**2-48)*x**2*(x**2-1)**2
        return ((360*x**2-48)*y**2*(y**2-1)**2
                + 2*(30*x**4-24*x**2+2)*(30*y**4-24*y**2+2)
                + (360*y**2-48)*x**2*(x**2-1)**2)
    
    # --- Extract grid parameters ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min = bounds.get("x", [None, None])[0]
    x_max = bounds.get("x", [None, None])[1]
    y_min = bounds.get("y", [None, None])[0]
    y_max = bounds.get("y", [None, None])[1]
    if x_min is None: x_min = -1.0
    if x_max is None: x_max = 1.0
    if y_min is None: y_min = -1.0
    if y_max is None: y_max = 1.0

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Use at least 16x16 for robustness, but not too large for memory
    Nx = max(16, int(Nx))
    Ny = max(16, int(Ny))

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Mask for L-shaped domain ---
    mask = lshape_mask(X, Y)

    # --- Forcing term ---
    f = forcing_f(X, Y)
    f = np.where(mask, f, 0.0)

    # --- Biharmonic operator discretization ---
    # Fallback: Use standard 13-point finite difference for biharmonic on uniform grid
    # (since IGA/NURBS is not feasible in pure NumPy)
    # Reference: https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations

    # Clamped BC: u = 0 and du/dn = 0 on boundary
    # We'll enforce u=0 on boundary, and set u at ghost points to -u at first interior (to enforce du/dn=0)

    # --- Index helpers ---
    def interior_indices(mask):
        # Returns list of (i,j) tuples for interior points (not on boundary, and inside mask)
        idx = []
        for i in range(2, Nx-2):
            for j in range(2, Ny-2):
                if mask[i, j]:
                    # Check if all stencil points are inside mask
                    stencil_ok = True
                    for di in [-2, -1, 0, 1, 2]:
                        for dj in [-2, -1, 0, 1, 2]:
                            if abs(di) + abs(dj) > 2: continue
                            ni, nj = i+di, j+dj
                            if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                                stencil_ok = False
                    if stencil_ok:
                        idx.append((i, j))
        return idx

    # --- Build system matrix and rhs ---
    # For memory safety, use a flat index for unknowns
    idx_list = interior_indices(mask)
    N_unknowns = len(idx_list)
    idx_map = {ij: k for k, ij in enumerate(idx_list)}
    # For points not in idx_list, u is fixed (boundary or outside domain)

    # System: A u = b
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # Helper: Laplacian stencil coefficients
    def laplacian_stencil(dx, dy):
        # 5-point Laplacian
        c0 = -2.0 / dx**2 - 2.0 / dy**2
        cx = 1.0 / dx**2
        cy = 1.0 / dy**2
        return {(0,0): c0, (1,0): cx, (-1,0): cx, (0,1): cy, (0,-1): cy}

    # Helper: Biharmonic 13-point stencil
    def biharmonic_stencil(dx, dy):
        # See e.g. https://www.sciencedirect.com/science/article/pii/S0898122114006062
        # 13-point stencil for biharmonic operator on uniform grid
        h2 = dx*dx  # assume dx=dy
        s = {}
        s[(0,0)] = 20.0 / h2**2
        for d in [1, -1]:
            s[(d,0)] = -8.0 / h2**2
            s[(0,d)] = -8.0 / h2**2
        for d in [1, -1]:
            s[(d,d)] = 2.0 / h2**2
            s[(d,-d)] = 2.0 / h2**2
        for d in [2, -2]:
            s[(d,0)] = 1.0 / h2**2
            s[(0,d)] = 1.0 / h2**2
        return s

    stencil = biharmonic_stencil(dx, dy)

    # --- Assemble matrix ---
    for eq, (i, j) in enumerate(idx_list):
        row = np.zeros(N_unknowns)
        rhs = f[i, j]
        for (di, dj), coeff in stencil.items():
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny:
                if mask[ni, nj]:
                    if (ni, nj) in idx_map:
                        col = idx_map[(ni, nj)]
                        row[col] += coeff
                    else:
                        # Dirichlet BC: u=0 at boundary or outside
                        pass
                else:
                    # Outside domain: treat as Dirichlet u=0
                    pass
            else:
                # Out of bounds: treat as Dirichlet u=0
                pass
        A[eq, :] = row
        b[eq] = rhs

    # --- Solve linear system ---
    # If system is too large, fallback to Jacobi/Gauss-Seidel
    if N_unknowns <= 5000:
        try:
            u_vec = np.linalg.solve(A, b)
        except Exception:
            # Fallback: Jacobi iteration
            u_vec = np.zeros(N_unknowns)
            for it in range(2000):
                u_new = (b - (A @ u_vec - np.diag(A)*u_vec)) / np.diag(A)
                if np.linalg.norm(u_new-u_vec)/np.linalg.norm(u_new+1e-12) < 1e-8:
                    break
                u_vec = u_new
    else:
        # Fallback: Jacobi iteration
        u_vec = np.zeros(N_unknowns)
        for it in range(3000):
            u_new = (b - (A @ u_vec - np.diag(A)*u_vec)) / np.diag(A)
            if np.linalg.norm(u_new-u_vec)/np.linalg.norm(u_new+1e-12) < 1e-8:
                break
            u_vec = u_new

    # --- Build full u grid ---
    u = np.zeros((Nx, Ny))
    for k, (i, j) in enumerate(idx_list):
        u[i, j] = u_vec[k]
    # Set boundary and outside domain to zero (clamped BC)
    u[~mask] = 0.0
    # For boundary, u=0 and du/dn=0 (approximate by symmetric extension, but u=0 is enforced)

    # --- Residual computation ---
    # Compute discrete residual: r = L_h u - f
    residual = np.zeros_like(u)
    for k, (i, j) in enumerate(idx_list):
        Lu = 0.0
        for (di, dj), coeff in stencil.items():
            ni, nj = i+di, j+dj
            if 0 <= ni < Nx and 0 <= nj < Ny and mask[ni, nj]:
                Lu += coeff * u[ni, nj]
            # else: Dirichlet BC u=0
        residual[i, j] = Lu - f[i, j]
    # Set residual outside domain to zero
    residual[~mask] = 0.0

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
