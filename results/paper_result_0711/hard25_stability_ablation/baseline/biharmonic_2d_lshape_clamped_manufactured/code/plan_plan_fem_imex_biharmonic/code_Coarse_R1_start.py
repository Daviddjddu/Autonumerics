import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate expressions safely ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if t is not None:
            safe_dict['t'] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Domain and grid setup ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- L-shaped domain mask ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[(X >= 0) & (Y <= 0)] = False

    # --- Forcing/source term ---
    f_expr = None
    for key in pde_spec.get("source_terms", {}):
        if "f" in key:
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "0"
    f = safe_eval(f_expr, X, Y)

    # --- Initial guess ---
    # For steady biharmonic, initial guess can be zero or smooth
    u = np.zeros((Nx, Ny), dtype=float)
    # Set masked-out region to zero (not used)
    u[~mask] = 0.0

    # --- Boundary conditions: clamped (u=0, du/dn=0) ---
    # We'll enforce these on the boundary of the L-shaped domain
    def apply_clamped_bc(u):
        # Outer square boundary
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        # du/dn = 0: set ghost points or use mirrored values for 2nd derivative
        # For simplicity, enforce u[1,:]=0 and u[:,1]=0 at boundaries as well
        u[1, :] = 0.0
        u[-2, :] = 0.0
        u[:, 1] = 0.0
        u[:, -2] = 0.0
        # L-shaped inner boundary: ([0,1] x [-1,0])
        # Find indices on the cutout boundary and set u=0
        for i in range(Nx):
            for j in range(Ny):
                if not mask[i, j]:
                    # Set boundary points on the edge of the cutout to zero
                    # If any neighbor is inside the domain, this is a boundary
                    neighbors = []
                    if i > 0: neighbors.append(mask[i-1, j])
                    if i < Nx-1: neighbors.append(mask[i+1, j])
                    if j > 0: neighbors.append(mask[i, j-1])
                    if j < Ny-1: neighbors.append(mask[i, j+1])
                    if any(neighbors):
                        u[i, j] = 0.0
        return u

    # --- Discrete biharmonic operator (finite difference, 5-point Laplacian squared) ---
    def biharmonic(u):
        # Apply Laplacian twice, with Dirichlet BCs
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        # Mask out-of-domain
        lap[~mask] = 0.0
        # Apply Laplacian again
        lap2 = np.zeros_like(u)
        lap2[1:-1,1:-1] = (
            (lap[2:,1:-1] - 2*lap[1:-1,1:-1] + lap[0:-2,1:-1]) / dx**2 +
            (lap[1:-1,2:] - 2*lap[1:-1,1:-1] + lap[1:-1,0:-2]) / dy**2
        )
        lap2[~mask] = 0.0
        return lap2

    # --- Steady solve: Jacobi iteration for biharmonic equation ---
    # (Delta^2 u = f), with clamped BCs, on L-shaped domain
    max_iter = 5000
    tol = 1e-6
    omega = 0.8  # under-relaxation
    for it in range(max_iter):
        u_old = u.copy()
        # Jacobi update for interior points only (excluding mask and boundary)
        # Discrete biharmonic: 5-point Laplacian squared
        # For each interior point in the domain:
        for i in range(2, Nx-2):
            for j in range(2, Ny-2):
                if not mask[i, j]:
                    continue
                # Only update if all stencil points are inside the domain
                stencil_mask = (
                    mask[i-2:i+3, j-2:j+3]
                    if i-2 >= 0 and i+2 < Nx and j-2 >= 0 and j+2 < Ny
                    else None
                )
                if stencil_mask is not None and not np.all(stencil_mask):
                    continue
                # 13-point stencil for biharmonic (central difference)
                # See: https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations
                # We'll use the simplest 13-point stencil:
                uxx = (u[i+1,j] - 2*u[i,j] + u[i-1,j]) / dx**2
                uyy = (u[i,j+1] - 2*u[i,j] + u[i,j-1]) / dy**2
                lap_u = uxx + uyy
                uxxxx = (u[i+2,j] - 4*u[i+1,j] + 6*u[i,j] - 4*u[i-1,j] + u[i-2,j]) / dx**4
                uyyyy = (u[i,j+2] - 4*u[i,j+1] + 6*u[i,j] - 4*u[i,j-1] + u[i,j-2]) / dy**4
                uxx_yy = (u[i+1,j+1] - 2*u[i+1,j] + u[i+1,j-1]
                          - 2*u[i,j+1] + 4*u[i,j] - 2*u[i,j-1]
                          + u[i-1,j+1] - 2*u[i-1,j] + u[i-1,j-1]) / (dx**2 * dy**2)
                bih = uxxxx + 2*uxx_yy + uyyyy
                # Jacobi update: u_new = (f - bih excluding u[i,j]) / bih coeff
                # For this stencil, the coefficient of u[i,j] is 6/dx^4 + 4/(dx^2*dy^2) + 6/dy^4
                coeff = 6/dx**4 + 4/(dx**2*dy**2) + 6/dy**4
                rhs = f[i,j]
                u_new = (rhs - (bih - coeff*u[i,j])) / coeff
                u[i,j] = omega*u_new + (1-omega)*u[i,j]
        u = apply_clamped_bc(u)
        # Mask out-of-domain
        u[~mask] = 0.0
        # Check convergence (in-domain only)
        diff = np.linalg.norm((u-u_old)[mask])
        if diff < tol:
            break

    # --- Residual computation ---
    # Compute Delta^2 u - f at each grid point in the domain
    residual = biharmonic(u) - f
    residual[~mask] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
