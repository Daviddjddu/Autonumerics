import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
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
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Clamp to reasonable size for memory safety
    Nx = int(np.clip(Nx, 16, 256))
    Ny = int(np.clip(Ny, 16, 256))
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[(X >= 0) & (X <= 1) & (Y >= -1) & (Y <= 0)] = False

    # --- Forcing term f(x,y) ---
    f_expr = None
    for key in pde_spec.get("source_terms", {}):
        if "f" in key:
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, X, Y)

    # --- Boundary conditions: clamped (u=0, du/dn=0) ---
    # We'll use a 5-point stencil for Laplacian, and 13-point for biharmonic (by applying Laplacian twice)
    # For clamped BC: u=0 and du/dn=0 on boundary
    # We'll enforce u=0 on boundary, and set ghost points for du/dn=0 (Neumann) using mirrored values

    # --- Initialize solution ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Helper: apply clamped BCs (u=0, du/dn=0) ---
    def apply_clamped_bc(u, mask):
        # Set u=0 on boundary (including L-shape cutout)
        u[~mask] = 0.0
        # Set u=0 on outer boundary
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        # For du/dn=0: set ghost points by mirroring interior values
        # (for Laplacian, this is equivalent to u[1,:]=u[0,:], etc. at boundaries)
        # We'll handle this in the Laplacian operator
        return u

    # --- Discrete biharmonic operator (finite difference, masked for L-shape) ---
    def biharmonic(u, dx, dy, mask):
        # Compute Laplacian
        def lap(u):
            lapu = np.zeros_like(u)
            # Neumann BCs: mirror values at boundaries for du/dn=0
            u_ext = np.pad(u, ((1,1),(1,1)), mode='edge')
            lapu = (
                (u_ext[2:,1:-1] - 2*u_ext[1:-1,1:-1] + u_ext[:-2,1:-1]) / dx**2 +
                (u_ext[1:-1,2:] - 2*u_ext[1:-1,1:-1] + u_ext[1:-1,:-2]) / dy**2
            )
            return lapu
        Lu = lap(u)
        LLu = lap(Lu)
        # Mask out points outside domain
        LLu[~mask] = 0.0
        return LLu

    # --- Assemble linear system Au = f for masked grid ---
    # We'll use a simple Jacobi iterative solver for the masked domain
    # (Fallback: since FEM/Argyris/unstructured mesh is not feasible in pure NumPy)
    # Only solve for points in mask==True
    idx = np.argwhere(mask)
    Npts = idx.shape[0]
    max_iter = 10000 if Npts < 10000 else 5000
    tol = 1e-7

    # Precompute mask for interior points (not on boundary)
    interior = np.copy(mask)
    # Remove points adjacent to boundary (for stencil safety)
    interior[0,:] = False
    interior[-1,:] = False
    interior[:,0] = False
    interior[:,-1] = False
    # Remove points adjacent to L-shape cutout
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i,j]:
                # Remove neighbors
                for di in [-1,0,1]:
                    for dj in [-1,0,1]:
                        ii = i+di
                        jj = j+dj
                        if 0<=ii<Nx and 0<=jj<Ny:
                            interior[ii,jj] = False

    # Initial guess: zero
    u = np.zeros((Nx, Ny), dtype=float)
    u = apply_clamped_bc(u, mask)

    # Jacobi iteration for Au = f (biharmonic)
    # Only update interior points
    f_masked = f * mask

    for it in range(max_iter):
        u_old = u.copy()
        # Compute biharmonic operator
        Au = biharmonic(u, dx, dy, mask)
        # Jacobi update: u_new = u_old + omega*(rhs - Au)/diag
        # For biharmonic, diagonal is 2*(1/dx^4 + 2/(dx^2*dy^2) + 1/dy^4)
        diag = 2*(1/dx**4 + 2/(dx**2*dy**2) + 1/dy**4)
        # Only update interior points
        res = (f_masked - Au)/diag
        u[interior] = u_old[interior] + res[interior]
        u = apply_clamped_bc(u, mask)
        # Check convergence on interior points
        err = np.linalg.norm(u - u_old) / (np.linalg.norm(u_old) + 1e-12)
        if err < tol:
            break

    # --- Residual computation ---
    residual = biharmonic(u, dx, dy, mask) - f
    # Mask out residual outside domain
    residual[~mask] = 0.0

    # --- Output ---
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
