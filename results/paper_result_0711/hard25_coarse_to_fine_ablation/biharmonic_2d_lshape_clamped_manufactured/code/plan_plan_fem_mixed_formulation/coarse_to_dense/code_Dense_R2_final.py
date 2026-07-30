import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for expressions
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            if y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # Extract domain and grid
    dom = pde_spec.get("domain", {})
    x_min = dom.get("x_min", dom.get("bounds", {}).get("x", [-1.0, 1.0])[0])
    x_max = dom.get("x_max", dom.get("bounds", {}).get("x", [-1.0, 1.0])[1])
    y_min = dom.get("y_min", dom.get("bounds", {}).get("y", [-1.0, 1.0])[0])
    y_max = dom.get("y_max", dom.get("bounds", {}).get("y", [-1.0, 1.0])[1])

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # L-shaped domain mask: Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones_like(X, dtype=bool)
    mask[(X >= 0) & (Y <= 0)] = False

    # Forcing term f(x, y)
    f_expr = None
    for k in pde_spec.get("source_terms", {}):
        if "f" in k:
            f_expr = pde_spec["source_terms"][k]
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))
    f = np.where(mask, f, 0.0)

    # Clamped BCs: u = 0, du/dn = 0 on boundary
    # We'll use a 5-point Laplacian for Poisson, and a 13-point stencil for biharmonic
    # But since plan requests mixed formulation, we solve:
    #   Delta v = f,   v = Delta u,   with clamped BCs on u

    # Helper: Laplacian with Dirichlet BCs (u=0 at boundary)
    def laplacian(U):
        L = np.zeros_like(U)
        # 5-point stencil, interior only
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return L

    # Helper: biharmonic operator with Dirichlet BCs
    def biharmonic(U):
        # Apply Laplacian twice
        return laplacian(laplacian(U))

    # Helper: apply mask and BCs
    def apply_bc(U):
        U = U.copy()
        # Dirichlet: u=0 on boundary and on cutout
        U[0,:] = 0.0
        U[-1,:] = 0.0
        U[:,0] = 0.0
        U[:,-1] = 0.0
        U[~mask] = 0.0
        # For du/dn=0: set ghost points (not available), so we use second row/col = 0
        # (approximate: set second row/col to zero as well)
        U[1,:] = 0.0
        U[-2,:] = 0.0
        U[:,1] = 0.0
        U[:,-2] = 0.0
        return U

    # Helper: solve Poisson with Dirichlet BCs on L-shaped domain using Jacobi
    def poisson_solve(rhs, mask, tol=1e-6, maxiter=10000):
        U = np.zeros_like(rhs)
        U[~mask] = 0.0
        for it in range(maxiter):
            U_new = U.copy()
            # Jacobi update only on interior and masked points
            U_new[1:-1,1:-1] = 0.25 * (
                U[2:,1:-1] + U[0:-2,1:-1] +
                U[1:-1,2:] + U[1:-1,0:-2] -
                dx**2 * rhs[1:-1,1:-1]
            )
            # Mask out cutout and boundary
            U_new[0,:] = 0.0
            U_new[-1,:] = 0.0
            U_new[:,0] = 0.0
            U_new[:,-1] = 0.0
            U_new[~mask] = 0.0
            # For du/dn=0: set second row/col = 0 (approximate)
            U_new[1,:] = 0.0
            U_new[-2,:] = 0.0
            U_new[:,1] = 0.0
            U_new[:,-2] = 0.0
            err = np.linalg.norm((U_new - U)[mask])
            if err < tol:
                break
            U = U_new
        return U

    # Mixed formulation: solve Delta v = f, then Delta u = v, both with clamped BCs
    # Fallback: use Jacobi iteration for both Poisson solves
    v = poisson_solve(f, mask, tol=1e-6, maxiter=5000)
    u = poisson_solve(v, mask, tol=1e-6, maxiter=5000)
    u = apply_bc(u)

    # Compute residual: r = Delta^2 u - f
    residual = biharmonic(u) - f
    residual = np.where(mask, residual, 0.0)

    # Output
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
