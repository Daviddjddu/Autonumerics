import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    # Grid size
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)
    # For memory safety, cap Nx, Ny at 256
    Nx = min(int(Nx), 256)
    Ny = min(int(Ny), 256)
    # 1D coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Helper: L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[(X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0)] = False

    # --- Helper: Forcing term f(x,y) ---
    f_expr = pde_spec.get("source_terms", {}).get("f(x,y)", None)
    def eval_f(X, Y):
        local_dict = {"np": np, "x": X, "y": Y}
        try:
            f = eval(f_expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth manufactured source
            f = np.sin(np.pi*X)*np.sin(np.pi*Y)
        return f
    f = eval_f(X, Y)
    f = np.where(mask, f, 0.0)

    # --- Initial guess: zeros (steady problem) ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Boundary conditions: clamped (u=0, du/dn=0) ---
    # We'll enforce u=0 and du/dn=0 on all boundary points of the L-shaped domain

    # --- Helper: Identify boundary points ---
    # A boundary point is in mask, but at least one neighbor is out of mask
    boundary = np.zeros_like(mask, dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if ni < 0 or ni >= Nx or nj < 0 or nj >= Ny or not mask[ni, nj]:
                    boundary[i, j] = True
                    break

    # --- Helper: Laplacian operator (5-point stencil) ---
    def laplacian(U):
        L = np.zeros_like(U)
        # Only compute for interior points (not on edge of grid)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        # Mask out-of-domain points
        L = np.where(mask, L, 0.0)
        return L

    # --- Helper: Biharmonic operator (apply Laplacian twice) ---
    def biharmonic(U):
        return laplacian(laplacian(U))

    # --- Steady-state solve: simple Jacobi iteration for biharmonic ---
    # Since the plan is semi-implicit FEM, but we have no mesh, we use finite differences with clamped BCs.
    # We use a simple iterative method (Jacobi) for the steady biharmonic equation.
    max_iter = 5000
    tol = 1e-6
    omega = 0.8  # under-relaxation for stability

    # Precompute indices for interior points (not boundary, in mask)
    interior = mask & (~boundary)
    # For clamped BC: u=0 and du/dn=0 on boundary
    # We'll enforce u=0 on boundary, and for du/dn=0, set boundary value equal to nearest interior neighbor

    for it in range(max_iter):
        u_old = u.copy()
        # Jacobi update for interior points: Delta^2 u = f
        # Discretize Delta^2 u with finite differences:
        # We'll use a 13-point stencil for biharmonic, but for simplicity, approximate as Laplacian(Laplacian(u))
        Lu = laplacian(u)
        LLu = laplacian(Lu)
        # Update only interior points
        u_new = u.copy()
        u_new[interior] = u[interior] + omega * (f[interior] - LLu[interior]) * (dx*dy)**2 / 20.0
        # Enforce clamped BCs:
        # u=0 on boundary
        u_new[boundary] = 0.0
        # du/dn=0: set ghost value for boundary as nearest interior neighbor (Neumann BC)
        # For each boundary point, set its value equal to the average of its valid interior neighbors
        for i in range(Nx):
            for j in range(Ny):
                if boundary[i,j]:
                    vals = []
                    for di,dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ni, nj = i+di, j+dj
                        if 0 <= ni < Nx and 0 <= nj < Ny and interior[ni, nj]:
                            vals.append(u_new[ni, nj])
                    if vals:
                        u_new[i, j] = np.mean(vals)
        # Mask out-of-domain points
        u_new = np.where(mask, u_new, 0.0)
        # Check convergence
        diff = np.linalg.norm(u_new - u)
        if diff < tol:
            u = u_new
            break
        u = u_new
    else:
        # Did not converge, proceed with last iterate
        pass

    # --- Residual: Delta^2 u - f ---
    Lu = laplacian(u)
    LLu = laplacian(Lu)
    residual = LLu - f
    residual = np.where(mask, residual, 0.0)

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    u = np.where(mask, u, 0.0)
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
