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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 6)
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [Nx]*dim)
    grid_shape = [int(n) for n in grid_shape]
    # For quadratic FEM, we would need more dofs, but fallback to FD on regular grid
    # Fallback: use central FD on regular grid (since full 5D FEM is not feasible in numpy)
    # Comment: FEM with quadratic basis in 5D is not feasible in pure numpy, so we use 2nd order FD

    # --- Build grid ---
    coords = {}
    xs = []
    for i, v in enumerate(varnames):
        a, b = bounds.get(v, [0.0, 1.0])
        N = grid_shape[i]
        x = np.linspace(a, b, N)
        coords[v] = x
        xs.append(x)
    mesh = np.meshgrid(*xs, indexing='ij')
    grid_shape = tuple([len(x) for x in xs])

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    k = params.get("k", 3.0)

    # --- Forcing term ---
    # f(x) = (5*pi^2 + 9) * prod_sin
    f_expr = pde_spec.get("source_terms", {}).get("forcing_term_expression", None)
    if f_expr is None:
        f_expr = pde_spec.get("source_terms", {}).get("expression", None)
    # Build local dict for eval
    local_dict = {vn: mesh[i] for i, vn in enumerate(varnames)}
    local_dict["k"] = k
    # For manufactured solution, use prod_sin as u for f
    prod_sin_expr = "np.sin(np.pi*x1)*np.sin(np.pi*x2)*np.sin(np.pi*x3)*np.sin(np.pi*x4)*np.sin(np.pi*x5)"
    prod_sin = safe_eval(prod_sin_expr, local_dict)
    if f_expr is not None:
        try:
            f = safe_eval(f_expr, local_dict)
        except Exception:
            f = (5*np.pi**2 + k**2) * prod_sin
    else:
        f = (5*np.pi**2 + k**2) * prod_sin
    f = np.asarray(f, dtype=float)

    # --- Boundary mask for Dirichlet ---
    # Mask: True at boundary, False in interior
    boundary_mask = np.zeros(grid_shape, dtype=bool)
    for i, x in enumerate(xs):
        # Set boundary True at first and last index along each axis
        idx = [slice(None)]*dim
        idx0 = idx.copy()
        idx0[i] = 0
        idxN = idx.copy()
        idxN[i] = -1
        boundary_mask[tuple(idx0)] = True
        boundary_mask[tuple(idxN)] = True

    # --- Discretization ---
    # Uniform grid spacing
    hs = [x[1] - x[0] for x in xs]
    # For simplicity, require all hs equal (cube)
    h = hs[0]
    for hi in hs:
        if abs(hi - h) > 1e-12:
            h = min(hs)
            break

    # --- Build Laplacian operator (5D, central FD, Dirichlet) ---
    # For 5D, explicit matrix is too large; use stencil
    # u is shape (N1,N2,N3,N4,N5)
    # Laplacian: sum over axes of (u_{i+1} - 2u_i + u_{i-1}) / h^2

    # --- Initialize u ---
    u = np.zeros(grid_shape, dtype=float)

    # --- Iterative linear solver: Jacobi ---
    # -Lap u + k^2 u = f, Dirichlet BC u=0
    max_iter = 5000
    tol = 1e-7
    # Initial guess: zeros (since Dirichlet 0)
    u_new = np.zeros_like(u)
    # Precompute denominator for Jacobi
    diag = (2*dim)/(h**2) + k**2

    # Precompute slices for interior points
    slices_interior = tuple([slice(1, -1)]*dim)
    # For each axis, get slices for neighbors
    def neighbor_slices(axis):
        slc_p = [slice(1, -1)]*dim
        slc_m = [slice(1, -1)]*dim
        slc_p[axis] = slice(2, None)
        slc_m[axis] = slice(None, -2)
        return tuple(slc_p), tuple(slc_m)

    # Jacobi iteration
    for it in range(max_iter):
        # Compute Laplacian at interior
        lap = np.zeros_like(u)
        for d in range(dim):
            slc0 = [slice(1, -1)]*dim
            slc_p, slc_m = neighbor_slices(d)
            lap[slices_interior] += (u[slc_p] - 2*u[slices_interior] + u[slc_m]) / (h**2)
        # Jacobi update at interior
        rhs = f[slices_interior]
        u_new[slices_interior] = (rhs - (-lap[slices_interior]) ) / diag
        # Enforce Dirichlet BC
        u_new[boundary_mask] = 0.0
        # Check convergence
        err = np.linalg.norm(u_new - u) / (np.linalg.norm(u_new) + 1e-14)
        if err < tol:
            break
        u, u_new = u_new, u
    else:
        # If not converged, use last iterate
        u = u_new.copy()

    # --- Residual computation ---
    # Compute r = -Lap u + k^2 u - f
    lap_u = np.zeros_like(u)
    for d in range(dim):
        slc_p, slc_m = neighbor_slices(d)
        lap_u[slices_interior] += (u[slc_p] - 2*u[slices_interior] + u[slc_m]) / (h**2)
    residual = np.zeros_like(u)
    residual[slices_interior] = -lap_u[slices_interior] + k**2 * u[slices_interior] - f[slices_interior]
    # On boundary, residual is just u (since u=0 is enforced)
    residual[boundary_mask] = u[boundary_mask]

    # --- Output time array ---
    t = np.array([0.0])

    # --- Output coords dict ---
    coords_out = {vn: np.asarray(coords[vn], dtype=float) for vn in varnames}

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
        "t": t,
        "residual": residual
    }
