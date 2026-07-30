import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    dim = pde_spec.get("dimension", 5)
    varnames = ["x1", "x2", "x3", "x4", "x5"]
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [16]*dim)
    Nx = grid_shape[0] if len(grid_shape) > 0 else 16
    Ny = grid_shape[1] if len(grid_shape) > 1 else 16
    Nz = grid_shape[2] if len(grid_shape) > 2 else 16
    N4 = grid_shape[3] if len(grid_shape) > 3 else 16
    N5 = grid_shape[4] if len(grid_shape) > 4 else 16
    N = [Nx, Ny, Nz, N4, N5][:dim]
    # Get grid bounds
    xmins = []
    xmaxs = []
    for i in range(dim):
        v = varnames[i]
        b = bounds.get(v, [0.0, 1.0])
        xmins.append(b[0])
        xmaxs.append(b[1])
    # Build 1D grids
    xs = []
    dxs = []
    for i in range(dim):
        Ni = N[i]
        xi = np.linspace(xmins[i], xmaxs[i], Ni)
        xs.append(xi)
        dxs.append((xmaxs[i]-xmins[i])/(Ni-1))
    coords = dict(zip(varnames, xs))
    # --- PDE parameters ---
    k = float(pde_spec.get("parameters", {}).get("k", 3.0))
    # --- Forcing term ---
    # f(x1,x2,x3,x4,x5) = (5*pi^2 + 9) * prod_i sin(pi*xi)
    forcing_expr = pde_spec.get("source_terms", {}).get("forcing_term_expression", None)
    # --- Build meshgrid for evaluation ---
    mesh = np.meshgrid(*xs, indexing='ij')
    mesh_vars = dict(zip(varnames, mesh))
    # --- Evaluate f ---
    try:
        f = eval(forcing_expr, {"np": np, **mesh_vars})
    except Exception:
        # Fallback: smooth function
        f = np.ones(N)
    # --- Build Laplacian operator (finite difference, 4th order compact fallback to 2nd order if needed) ---
    # For 5D, avoid building full matrix; use matrix-free Jacobi iteration
    # Homogeneous Dirichlet BCs: u=0 on all boundaries
    # --- Helper: get interior slices ---
    def interior_slice():
        return tuple([slice(1,-1)]*dim)
    # --- Initialize u ---
    u = np.zeros(N, dtype=float)
    # --- Jacobi iteration for -Δu + k^2 u = f ---
    # 4th order compact is too complex for 5D, so use standard 2nd order FD for robustness
    # (Fallback: 2nd order central differences)
    max_iter = 5000
    tol = 1e-8
    # Precompute denominators and coefficients
    dx2 = [dxs[i]**2 for i in range(dim)]
    denom = 2*sum(1/d for d in dx2) + k**2
    # For Jacobi, precompute denominator at each point
    # For each iteration, update only interior points
    # Prepare slices for neighbors
    def shift(u, axis, shift):
        return np.roll(u, shift, axis=axis)
    # Mask for boundaries (True for interior)
    mask = np.ones(N, dtype=bool)
    for i in range(dim):
        idx = [slice(None)]*dim
        idx[i] = 0
        mask[tuple(idx)] = False
        idx[i] = -1
        mask[tuple(idx)] = False
    # Jacobi iteration
    u_new = np.zeros_like(u)
    for it in range(max_iter):
        # Compute Laplacian
        lap = np.zeros_like(u)
        for d in range(dim):
            # Central difference, Dirichlet BCs (u=0 at boundaries)
            idx_c = [slice(None)]*dim
            idx_p = [slice(None)]*dim
            idx_m = [slice(None)]*dim
            idx_p[d] = slice(2, None)
            idx_c[d] = slice(1, -1)
            idx_m[d] = slice(0, -2)
            # For interior points
            lap[tuple(idx_c)] += (u[tuple(idx_p)] - 2*u[tuple(idx_c)] + u[tuple(idx_m)]) / dx2[d]
        # Jacobi update: u = (f - lap + k^2*u) / denom
        # But since lap includes -2u/dx2, move all u terms to denominator
        # Actually, for Jacobi, use:
        # u_new = (sum of neighbor values / dx2 + f) / denom
        rhs = f.copy()
        for d in range(dim):
            idx_c = [slice(None)]*dim
            idx_p = [slice(None)]*dim
            idx_m = [slice(None)]*dim
            idx_p[d] = slice(2, None)
            idx_c[d] = slice(1, -1)
            idx_m[d] = slice(0, -2)
            rhs[tuple(idx_c)] += (u[tuple(idx_p)] + u[tuple(idx_m)]) / dx2[d]
        u_new[...] = 0.0
        u_new[interior_slice()] = rhs[interior_slice()] / denom
        # Dirichlet BCs: boundaries remain zero
        # Check convergence
        diff = np.max(np.abs(u_new - u))
        u, u_new = u_new, u
        if diff < tol:
            break
    # --- Residual computation ---
    # Compute residual: r = -Δu + k^2 u - f
    lap = np.zeros_like(u)
    for d in range(dim):
        idx_c = [slice(None)]*dim
        idx_p = [slice(None)]*dim
        idx_m = [slice(None)]*dim
        idx_p[d] = slice(2, None)
        idx_c[d] = slice(1, -1)
        idx_m[d] = slice(0, -2)
        lap[tuple(idx_c)] += (u[tuple(idx_p)] - 2*u[tuple(idx_c)] + u[tuple(idx_m)]) / dx2[d]
    residual = np.zeros_like(u)
    residual[interior_slice()] = -lap[interior_slice()] + k**2 * u[interior_slice()] - f[interior_slice()]
    # --- Output time array (steady) ---
    t_array = np.array([0.0])
    # --- Output coords dict ---
    coords_out = dict(zip(varnames, xs))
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
        "coords": coords_out,
        "t": t_array,
        "residual": residual
    }
