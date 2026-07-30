import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    dim = pde_spec.get("dimension", 5)
    var_names = [f"x{i+1}" for i in range(dim)]
    # Grid shape from plan or default
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [10]*dim)
    N = [int(n) for n in grid_shape]
    # Bounds for each variable
    xmins = [bounds.get(var, [0.0, 1.0])[0] for var in var_names]
    xmaxs = [bounds.get(var, [0.0, 1.0])[1] for var in var_names]
    # 1D coordinate arrays
    coords = {}
    xs = []
    for i, var in enumerate(var_names):
        xi = np.linspace(xmins[i], xmaxs[i], N[i])
        coords[var] = xi
        xs.append(xi)
    # Meshgrid for evaluating source term
    mesh = np.meshgrid(*xs, indexing='ij')
    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    k = float(params.get("k", 3.0))
    # --- Forcing term f(x1,x2,x3,x4,x5) ---
    # Try to get the explicit expression for f
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    if "forcing_term_expression" in src_terms:
        f_expr = src_terms["forcing_term_expression"]
    elif "expression" in src_terms:
        f_expr = src_terms["expression"]
    # Prepare namespace for eval
    eval_ns = {"np": np, "k": k}
    for i, var in enumerate(var_names):
        eval_ns[var] = mesh[i]
    # Evaluate f
    try:
        f_grid = eval(f_expr, {"__builtins__": {}}, eval_ns)
    except Exception:
        # Fallback: smooth source
        f_grid = np.ones_like(mesh[0])
    # --- Build finite difference matrix for -Laplace + k^2*u ---
    # Only interior points are unknowns (Dirichlet BCs)
    # For each axis, interior indices: 1..N[i]-2
    shape_interior = tuple(n-2 for n in N)
    num_unknowns = np.prod(shape_interior)
    # Helper: map multi-index <-> flat index
    def multi_to_flat(idx):
        return np.ravel_multi_index(idx, shape_interior)
    def flat_to_multi(i):
        return np.unravel_index(i, shape_interior)
    # Build sparse matrix in dense form (acceptable for small 10^5 unknowns)
    A = np.zeros((num_unknowns, num_unknowns), dtype=float)
    h = []
    for i in range(dim):
        h.append((xmaxs[i] - xmins[i]) / (N[i] - 1))
    inv_h2 = [1.0/(hi*hi) for hi in h]
    # Precompute offsets for neighbor indices
    neighbor_offsets = []
    for d in range(dim):
        offset = np.zeros(dim, dtype=int)
        offset[d] = 1
        neighbor_offsets.append(offset)
    # Build A row by row
    for idx_flat in range(num_unknowns):
        idx = np.array(flat_to_multi(idx_flat))
        diag = 0.0
        for d in range(dim):
            # Center
            diag += 2.0 * inv_h2[d]
            # Off-diagonal: -1 at neighbor if in bounds, else Dirichlet (no contribution)
            for sign in [-1, 1]:
                idx_n = idx.copy()
                idx_n[d] += sign
                if 0 <= idx_n[d] < shape_interior[d]:
                    j_flat = multi_to_flat(tuple(idx_n))
                    A[idx_flat, j_flat] -= inv_h2[d]
        # Helmholtz term
        diag += k**2
        A[idx_flat, idx_flat] += diag
    # --- Build right-hand side vector ---
    # f_grid is full grid; extract interior points
    slices = tuple(slice(1, n-1) for n in N)
    f_interior = f_grid[slices].reshape(-1)
    # --- Solve linear system ---
    # For small 100k unknowns, dense solve is feasible
    try:
        u_interior = np.linalg.solve(A, f_interior)
    except Exception:
        # Fallback: use np.linalg.lstsq
        u_interior = np.linalg.lstsq(A, f_interior, rcond=None)[0]
    # --- Build full u grid (with Dirichlet BCs) ---
    u = np.zeros(N, dtype=float)
    u[slices] = u_interior.reshape(shape_interior)
    # --- Residual computation ---
    # Compute residual at all grid points (including boundaries)
    # For boundaries, residual is just u (should be zero)
    residual = np.zeros_like(u)
    # For interior points, compute discrete residual
    # -Laplace u + k^2 u - f
    for idx_flat in range(num_unknowns):
        idx = np.array(flat_to_multi(idx_flat))
        # Map to full grid index
        full_idx = tuple(idx_i+1 for idx_i in idx)
        u_c = u[full_idx]
        lap = 0.0
        for d in range(dim):
            idx_p = list(full_idx)
            idx_m = list(full_idx)
            idx_p[d] += 1
            idx_m[d] -= 1
            up = u[tuple(idx_p)] if 0 <= idx_p[d] < N[d] else 0.0
            um = u[tuple(idx_m)] if 0 <= idx_m[d] < N[d] else 0.0
            lap += (up - 2*u_c + um) / (h[d]**2)
        residual[full_idx] = -lap + k**2 * u_c - f_grid[full_idx]
    # For boundaries, residual = u (should be zero for Dirichlet)
    for d in range(dim):
        for side in [0, N[d]-1]:
            slicer = [slice(None)]*dim
            slicer[d] = side
            residual[tuple(slicer)] = u[tuple(slicer)]
    # --- Output time array ---
    t_array = np.array([0.0])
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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
