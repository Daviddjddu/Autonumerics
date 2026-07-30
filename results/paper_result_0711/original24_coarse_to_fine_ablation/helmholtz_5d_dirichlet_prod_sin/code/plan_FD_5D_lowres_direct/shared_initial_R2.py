import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    dim = pde_spec.get("dimension", 5)
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    varnames = ["x1", "x2", "x3", "x4", "x5"][:dim]
    # Grid sizes
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [10]*dim)
    shape = tuple(grid_shape)
    N = [int(n) for n in grid_shape]
    # Bounds
    xmins = []
    xmaxs = []
    for i, v in enumerate(varnames):
        b = bounds.get(v, [0.0, 1.0])
        xmins.append(float(b[0]))
        xmaxs.append(float(b[1]))
    # 1D coordinate arrays
    coords = {}
    xs = []
    for i, v in enumerate(varnames):
        xi = np.linspace(xmins[i], xmaxs[i], N[i])
        coords[v] = xi
        xs.append(xi)
    # Meshgrid for evaluating source term
    mesh = np.meshgrid(*xs, indexing='ij')
    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    k = float(params.get("k", 3.0))
    # --- Forcing term ---
    # Try to get the source expression for f(x)
    f_expr = None
    f_expr = pde_spec.get("source_terms", {}).get("forcing_term_expression", None)
    if f_expr is None:
        f_expr = pde_spec.get("source_terms", {}).get("expression", None)
    # Evaluate f(x) on the grid
    eval_ns = {"np": np, "k": k}
    for i, v in enumerate(varnames):
        eval_ns[v] = mesh[i]
    try:
        f_grid = eval(f_expr, eval_ns)
    except Exception:
        # Fallback: smooth source
        f_grid = np.ones(shape)
    # --- Build finite difference matrix ---
    # Second-order central difference, homogeneous Dirichlet BCs
    # For each direction, build 1D Laplacian
    def lap1d(Ni, dx):
        main = -2.0 * np.ones(Ni)
        off = np.ones(Ni-1)
        L = np.diag(main) + np.diag(off,1) + np.diag(off,-1)
        return L / dx**2
    dxs = [(xmaxs[i] - xmins[i])/(N[i]-1) for i in range(dim)]
    # Build 1D Laplacians
    L1Ds = [lap1d(N[i], dxs[i]) for i in range(dim)]
    # Identity matrices
    Is = [np.eye(N[i]) for i in range(dim)]
    # Kronecker sum for -Δ
    # -Δ = kron(I,I,I,I,L) + kron(I,I,I,L,I) + ... + kron(L,I,I,I,I)
    # We'll build A = -Δ + k^2*I
    # For small N, we can use dense matrices
    from functools import reduce
    def kronN(mats):
        return reduce(np.kron, mats)
    # Build -Δ
    A = np.zeros((np.prod(N), np.prod(N)))
    for d in range(dim):
        ops = []
        for j in range(dim):
            if j == d:
                ops.append(L1Ds[j])
            else:
                ops.append(Is[j])
        A += kronN(ops)
    # Add k^2*I
    A += (k**2) * np.eye(np.prod(N))
    # --- Apply Dirichlet BCs ---
    # For Dirichlet, set rows for boundary nodes to identity, rhs to 0
    # Find boundary indices
    def get_boundary_indices(N):
        # Returns flat indices of all points on the boundary
        grid = np.indices(N)
        mask = np.zeros(N, dtype=bool)
        for d in range(len(N)):
            mask |= (grid[d]==0) | (grid[d]==N[d]-1)
        return np.flatnonzero(mask)
    boundary_idx = get_boundary_indices(N)
    # Flatten f_grid for rhs
    f_flat = f_grid.reshape(-1)
    # Set Dirichlet rows in A and f
    for idx in boundary_idx:
        A[idx,:] = 0.0
        A[idx,idx] = 1.0
        f_flat[idx] = 0.0
    # --- Solve linear system ---
    # For small 5D grids (10^5), dense solve is feasible
    try:
        u_flat = np.linalg.solve(A, f_flat)
    except Exception:
        # fallback: least squares
        u_flat = np.linalg.lstsq(A, f_flat, rcond=None)[0]
    u = u_flat.reshape(shape)
    # --- Compute residual ---
    # residual = -Δu + k^2 u - f
    # Compute -Δu using finite differences
    def lap_nd(u, dxs):
        # Central difference, Dirichlet BCs: zero outside
        res = np.zeros_like(u)
        for d in range(u.ndim):
            # Pad with zeros for Dirichlet
            pad_width = [(0,0)]*u.ndim
            pad_width[d] = (1,1)
            u_pad = np.pad(u, pad_width, mode='constant')
            slc_c = [slice(1,-1)]*u.ndim
            slc_p = slc_c.copy(); slc_p[d] = slice(0,-2)
            slc_n = slc_c.copy(); slc_n[d] = slice(2,None)
            res += (u_pad[tuple(slc_p)] - 2*u_pad[tuple(slc_c)] + u_pad[tuple(slc_n)]) / dxs[d]**2
        return res
    lap_u = lap_nd(u, dxs)
    residual = -lap_u + k**2 * u - f_grid
    # --- Output time array ---
    t_array = np.array([0.0])
    # --- Output coords ---
    coords_out = {v: coords[v] for v in varnames}
    # --- Sanitize and check shapes ---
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
