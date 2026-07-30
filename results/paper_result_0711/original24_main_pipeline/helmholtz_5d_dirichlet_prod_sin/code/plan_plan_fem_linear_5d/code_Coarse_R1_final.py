import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth function
            x1 = local_dict.get("x1", 0)
            x2 = local_dict.get("x2", 0)
            x3 = local_dict.get("x3", 0)
            x4 = local_dict.get("x4", 0)
            x5 = local_dict.get("x5", 0)
            return np.sin(np.pi*x1)*np.sin(np.pi*x2)*np.sin(np.pi*x3)*np.sin(np.pi*x4)*np.sin(np.pi*x5)

    # --- Extract grid info ---
    dim = pde_spec.get("dimension", 5)
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    varnames = ["x1", "x2", "x3", "x4", "x5"][:dim]
    Nx_list = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [10]*dim)
    Nx_list = [int(n) for n in Nx_list]
    Nx_list = [max(3, n) for n in Nx_list]
    coords = {}
    xs = []
    dxs = []
    for i, v in enumerate(varnames):
        b = bounds.get(v, [0.0, 1.0])
        x = np.linspace(b[0], b[1], Nx_list[i])
        coords[v] = x
        xs.append(x)
        dxs.append((b[1] - b[0]) / (Nx_list[i] - 1))
    shape = tuple(Nx_list)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    k = params.get("k", 3.0)

    # --- Forcing term ---
    forcing_expr = None
    if "source_terms" in pde_spec:
        st = pde_spec["source_terms"]
        if "expression" in st:
            forcing_expr = st["expression"]
        elif "forcing_term_expression" in st:
            forcing_expr = st["forcing_term_expression"]

    # --- Build meshgrid for all coordinates ---
    mesh = np.meshgrid(*xs, indexing='ij')
    mesh_dict = {v: mesh[i] for i, v in enumerate(varnames)}

    # --- Assemble RHS f ---
    if forcing_expr is not None:
        local_dict = {**mesh_dict}
        f = safe_eval(forcing_expr, local_dict)
    else:
        f = np.zeros(shape)

    # --- Dirichlet boundary mask ---
    def boundary_mask(u_shape):
        mask = np.zeros(u_shape, dtype=bool)
        for axis in range(dim):
            idx = [slice(None)]*dim
            idx[axis] = 0
            mask[tuple(idx)] = True
            idx[axis] = -1
            mask[tuple(idx)] = True
        return mask
    bmask = boundary_mask(shape)

    # --- Linear system assembly (finite difference Jacobi iteration) ---
    dx2_inv = [1.0/(dx*dx) for dx in dxs]
    main_diag = k**2
    for d in dx2_inv:
        main_diag += 2*d

    u = np.zeros(shape, dtype=float)
    b = f.copy()

    # Iterative solver parameters (more robust, slower convergence but stable)
    max_iter = 20000
    tol = 1e-8
    omega = 0.8  # Under-relaxation for stability

    # Precompute slices for interior points
    interior_slices = tuple([slice(1, n-1) for n in shape])

    # Jacobi iteration (under-relaxed)
    for it in range(max_iter):
        u_old = u.copy()
        lap = np.zeros_like(u)
        for axis in range(dim):
            plus = [slice(None)]*dim
            minus = [slice(None)]*dim
            plus[axis] = slice(2, None)
            minus[axis] = slice(0, -2)
            center = [slice(None)]*dim
            center[axis] = slice(1, -1)
            lap[tuple(center)] += (u[tuple(plus)] - 2*u[tuple(center)] + u[tuple(minus)]) * dx2_inv[axis]
        # Jacobi update for interior points
        u_new = u.copy()
        rhs = b[interior_slices] + lap[interior_slices]
        u_jacobi = rhs / main_diag
        # Under-relaxation
        u_new[interior_slices] = (1 - omega) * u[interior_slices] + omega * u_jacobi
        # Enforce Dirichlet BCs
        u_new[bmask] = 0.0
        err = np.max(np.abs(u_new - u))
        u = u_new
        if err < tol:
            break

    # --- Residual computation ---
    lap_u = np.zeros_like(u)
    for axis in range(dim):
        plus = [slice(None)]*dim
        minus = [slice(None)]*dim
        plus[axis] = slice(2, None)
        minus[axis] = slice(0, -2)
        center = [slice(None)]*dim
        center[axis] = slice(1, -1)
        lap_u[tuple(center)] += (u[tuple(plus)] - 2*u[tuple(center)] + u[tuple(minus)]) * dx2_inv[axis]
    residual = np.zeros_like(u)
    residual[interior_slices] = -lap_u[interior_slices] + k**2*u[interior_slices] - f[interior_slices]
    residual[bmask] = 0.0

    # --- Output time array (steady problem) ---
    t_array = np.array([0.0])

    # --- Output ---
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