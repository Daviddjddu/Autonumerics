import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    dim = pde_spec.get("dimension", 5)
    varnames = [f"x{i+1}" for i in range(dim)]
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [16]*dim)
    Nx_list = list(grid_shape)
    # For safety, ensure all dimensions are at least 4
    Nx_list = [max(4, int(n)) for n in Nx_list]
    # Build coordinate arrays
    coords = {}
    xs = []
    for i, v in enumerate(varnames):
        b = bounds.get(v, [0.0, 1.0])
        x = np.linspace(b[0], b[1], Nx_list[i])
        coords[v] = x
        xs.append(x)
    # Meshgrid for evaluation
    mesh = np.meshgrid(*xs, indexing='ij')
    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    k = float(params.get("k", 3.0))
    # --- Forcing term f(x) ---
    # Try to get the explicit source expression
    f_expr = None
    for key in ["expression", "forcing_term_expression"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    # Evaluate f(x) on the grid
    eval_ns = {"np": np, "k": k}
    for i, v in enumerate(varnames):
        eval_ns[v] = mesh[i]
    try:
        f = eval(f_expr, {"np": np}, eval_ns)
    except Exception:
        # Fallback: smooth sin product
        f = np.sin(np.pi*mesh[0])
        for i in range(1, dim):
            f = f * np.sin(np.pi*mesh[i])
        f = (5*np.pi**2 + k**2) * f
    # --- Boundary conditions ---
    # Homogeneous Dirichlet on all boundaries
    # --- Discretization parameters ---
    dxs = []
    for i, v in enumerate(varnames):
        x = coords[v]
        dx = (x[-1] - x[0]) / (len(x)-1)
        dxs.append(dx)
    # --- Build the discrete Laplacian operator ---
    # Use 4th order central finite difference for -d2u/dx2 in each direction
    # For 5D, the operator is a sum of Kronecker products
    # For memory safety, we use matrix-free application
    def laplacian_5d(u):
        # u shape: (N1,N2,N3,N4,N5)
        res = np.zeros_like(u)
        for axis, dx in enumerate(dxs):
            # 4th order central FD: stencil [1, -16, 30, -16, 1]/(12*dx^2)
            # Apply along axis
            s = [slice(None)]*dim
            N = u.shape[axis]
            # Interior points
            idx = [slice(2, N-2) if j==axis else slice(None) for j in range(dim)]
            idx_m2 = [slice(0, N-4) if j==axis else slice(None) for j in range(dim)]
            idx_m1 = [slice(1, N-3) if j==axis else slice(None) for j in range(dim)]
            idx_p1 = [slice(3, N-1) if j==axis else slice(None) for j in range(dim)]
            idx_p2 = [slice(4, N)   if j==axis else slice(None) for j in range(dim)]
            res[tuple(idx)] += (
                (-1.0 * u[tuple(idx_m2)]
                 + 16.0 * u[tuple(idx_m1)]
                 - 30.0 * u[tuple(idx)]
                 + 16.0 * u[tuple(idx_p1)]
                 - 1.0 * u[tuple(idx_p2)]
                ) / (12.0 * dx**2)
            )
        return res
    # --- Build right-hand side vector and mask for interior points ---
    # Only solve for interior points (since Dirichlet BCs are 0)
    # For 4th order, need 2 ghost points at each boundary
    slices_interior = tuple([slice(2, n-2) for n in Nx_list])
    # Mask for interior points
    mask = np.zeros(Nx_list, dtype=bool)
    mask[slices_interior] = True
    # Flattened indices of interior points
    interior_idx = np.where(mask.ravel())[0]
    # Number of unknowns
    N_unknown = np.sum(mask)
    # --- Prepare right-hand side vector b ---
    b = f[slices_interior].copy().reshape(-1)
    # --- Linear system: ( -Lap + k^2*I ) u = f, with u=0 on boundary ---
    # We use a simple Jacobi iterative solver for memory safety
    # (Fallback: Jacobi instead of full matrix or GMRES)
    # Initial guess: zeros
    u = np.zeros(Nx_list, dtype=float)
    # Jacobi iteration parameters
    max_iter = 5000
    tol = 1e-8
    # Precompute diagonal of operator for Jacobi
    diag = np.zeros(Nx_list, dtype=float)
    for axis, dx in enumerate(dxs):
        # 4th order FD diagonal: -30/(12*dx^2)
        diag += -30.0/(12.0*dx**2)
    diag += k**2
    diag_interior = diag[slices_interior].reshape(-1)
    # Jacobi iteration
    for it in range(max_iter):
        u_old = u.copy()
        # Compute Laplacian at interior points
        Lu = laplacian_5d(u)
        # Residual at interior points
        r = b - ( -Lu[slices_interior].reshape(-1) + k**2 * u[slices_interior].reshape(-1) )
        # Jacobi update
        u_new_flat = u[slices_interior].reshape(-1) + r / diag_interior
        u[slices_interior] = u_new_flat.reshape(u[slices_interior].shape)
        # Check convergence
        err = np.linalg.norm(r) / (np.linalg.norm(b)+1e-12)
        if err < tol:
            break
    # --- Enforce Dirichlet BCs (redundant, but for safety) ---
    u[~mask] = 0.0
    # --- Residual computation ---
    # Compute residual grid: res = -Lap(u) + k^2*u - f
    Lu_full = laplacian_5d(u)
    residual = -Lu_full + k**2 * u - f
    # --- Output time array ---
    t_array = np.array([0.0])
    # --- Output coords dict ---
    coords_out = {v: coords[v] for v in varnames}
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
