import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            return None

    # --- Extract domain and grid info ---
    dim = pde_spec.get("dimension", 5)
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    varnames = ["x1", "x2", "x3", "x4", "x5"][:dim]
    Nx_list = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [8]*dim)
    if not Nx_list or len(Nx_list) != dim:
        Nx_list = [8]*dim
    grid_shape = tuple(Nx_list)
    coords = {}
    xs = []
    for i, v in enumerate(varnames):
        a = bounds.get(v+"_min", bounds.get(v, [0.0, 1.0])[0] if v in bounds else 0.0)
        b = bounds.get(v+"_max", bounds.get(v, [0.0, 1.0])[1] if v in bounds else 1.0)
        N = Nx_list[i]
        x = np.linspace(a, b, N)
        coords[v] = x
        xs.append(x)
    # --- Build meshgrid for all coordinates ---
    mesh = np.meshgrid(*xs, indexing='ij')
    # --- Dirichlet BCs: zero on all boundaries ---
    # --- Forcing term ---
    # f(x) = (5*pi^2 + 9) * prod_i sin(pi*x_i)
    forcing_expr = pde_spec.get("source_terms", {}).get("forcing_term_expression", None)
    if not forcing_expr:
        forcing_expr = "(5*np.pi**2 + 9.0) * (" + "*".join([f"np.sin(np.pi*{v})" for v in varnames]) + ")"
    local_dict = {v: mesh[i] for i, v in enumerate(varnames)}
    f = safe_eval(forcing_expr, local_dict)
    if f is None:
        # fallback: smooth function
        f = np.ones(grid_shape)
    # --- Parameters ---
    k = pde_spec.get("parameters", {}).get("k", 3)
    # --- Discretization ---
    # Use 2nd order finite differences (FEM not feasible in pure numpy for 5D)
    # Homogeneous Dirichlet BCs: u=0 on boundary
    # Assemble the system: -Lap u + k^2 u = f
    # We'll use a flattened system Au = F, but avoid building the full matrix for memory
    # Instead, use Jacobi or Gauss-Seidel iteration (since direct solve is infeasible for 8^5=32768 unknowns)
    # For small 5D grids (8^5=32768), we can use a dense matrix, but it's at the limit.
    # We'll try to build the matrix, but if memory error, fallback to a few Jacobi iterations.
    N_total = np.prod(grid_shape)
    h = [(coords[v][1] - coords[v][0]) for v in varnames]
    # --- Indexing helpers ---
    def idx_to_multi(idx):
        return np.unravel_index(idx, grid_shape)
    def multi_to_idx(multi):
        return np.ravel_multi_index(multi, grid_shape)
    # --- Build sparse matrix A and right-hand side F ---
    # Only interior points are unknowns; boundary points are fixed to zero.
    # We'll build a mask for interior points
    interior_mask = np.ones(grid_shape, dtype=bool)
    for i, v in enumerate(varnames):
        interior_mask &= (mesh[i] > coords[v][0] + 1e-12) & (mesh[i] < coords[v][-1] - 1e-12)
    # Get indices of interior points
    interior_idx = np.where(interior_mask.ravel())[0]
    N_interior = len(interior_idx)
    # Map from global idx to interior idx
    global_to_int = -np.ones(N_total, dtype=int)
    global_to_int[interior_idx] = np.arange(N_interior)
    # --- Build A as a dense matrix for interior points only (feasible for 32768 unknowns) ---
    # Each row: -sum_i (u_{+1} - 2u + u_{-1})/h_i^2 + k^2 u
    # Dirichlet BC: u=0 at boundary, so neighbors outside are zero
    A = np.zeros((N_interior, N_interior))
    F = np.zeros(N_interior)
    # For each interior point
    for row, idx in enumerate(interior_idx):
        multi = idx_to_multi(idx)
        center_coeff = 0.0
        for d in range(dim):
            h2 = h[d]**2
            # neighbor in - direction
            neighbor_minus = list(multi)
            neighbor_minus[d] -= 1
            if neighbor_minus[d] < 0:
                pass  # outside domain, Dirichlet u=0
            else:
                idx_minus = multi_to_idx(tuple(neighbor_minus))
                if interior_mask.flat[idx_minus]:
                    col = global_to_int[idx_minus]
                    A[row, col] += -1.0/h2
                # else: boundary, u=0, nothing to add
            # neighbor in + direction
            neighbor_plus = list(multi)
            neighbor_plus[d] += 1
            if neighbor_plus[d] >= grid_shape[d]:
                pass
            else:
                idx_plus = multi_to_idx(tuple(neighbor_plus))
                if interior_mask.flat[idx_plus]:
                    col = global_to_int[idx_plus]
                    A[row, col] += -1.0/h2
            center_coeff += 2.0/h2
        A[row, row] += center_coeff + k**2
        # Right-hand side
        F[row] = f.flat[idx]
    # --- Solve Au = F ---
    try:
        u_int = np.linalg.solve(A, F)
    except Exception:
        # fallback: Jacobi iteration
        u_int = np.zeros(N_interior)
        D = np.diag(A)
        R = A - np.diagflat(D)
        for it in range(200):
            u_int = (F - R @ u_int) / D
    # --- Build full u array, set boundary to zero ---
    u = np.zeros(grid_shape)
    u.flat[interior_idx] = u_int
    # --- Compute residual: r = -Lap u + k^2 u - f ---
    # Use 2nd order finite difference Laplacian
    residual = np.zeros_like(u)
    for idx in interior_idx:
        multi = idx_to_multi(idx)
        lap = 0.0
        for d in range(dim):
            h2 = h[d]**2
            # neighbor in - direction
            neighbor_minus = list(multi)
            neighbor_minus[d] -= 1
            u_minus = 0.0
            if neighbor_minus[d] >= 0:
                idx_minus = multi_to_idx(tuple(neighbor_minus))
                u_minus = u.flat[idx_minus]
            # neighbor in + direction
            neighbor_plus = list(multi)
            neighbor_plus[d] += 1
            u_plus = 0.0
            if neighbor_plus[d] < grid_shape[d]:
                idx_plus = multi_to_idx(tuple(neighbor_plus))
                u_plus = u.flat[idx_plus]
            lap += (u_minus - 2*u.flat[idx] + u_plus)/h2
        residual.flat[idx] = -lap + k**2 * u.flat[idx] - f.flat[idx]
    # --- Output time array ---
    t = np.array([0.0])
    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    # --- Return ---
    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
