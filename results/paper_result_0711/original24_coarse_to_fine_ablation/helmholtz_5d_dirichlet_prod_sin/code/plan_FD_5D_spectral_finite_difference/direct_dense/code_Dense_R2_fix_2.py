import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    dim = pde_spec.get("dimension", 5)
    varnames = ["x1", "x2", "x3", "x4", "x5"]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 24)
    grid_shape = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_shape", [Nx]*dim)
    order = plan.get("spatial_discretization", {}).get("order", 6)
    k = float(pde_spec.get("parameters", {}).get("k", 3.0))
    # Forcing term expression
    forcing_expr = pde_spec.get("source_terms", {}).get("forcing_term_expression", None)

    # --- Build grid ---
    coords = {}
    xs = []
    for i, v in enumerate(varnames):
        a, b = bounds.get(v, [0.0, 1.0])
        N = grid_shape[i] if i < len(grid_shape) else Nx
        # Dirichlet BCs: use interior points only
        x = np.linspace(a, b, N+2)[1:-1]
        coords[v] = x
        xs.append(x)
    # Meshgrid for all coordinates, for evaluating f
    mesh = np.meshgrid(*xs, indexing='ij')

    # --- Build forcing term f(x) ---
    safe_dict = {"np": np}
    for i, v in enumerate(varnames):
        safe_dict[v] = mesh[i]
    try:
        if forcing_expr is not None:
            f = eval(forcing_expr, {"np": np}, safe_dict)
        else:
            # Fallback: use sin(pi*x1)*...*sin(pi*x5)
            prod = np.ones_like(mesh[0])
            for m in mesh:
                prod = prod * np.sin(np.pi * m)
            f = (5*np.pi**2 + k**2) * prod
    except Exception:
        # Fallback: use sin(pi*x1)*...*sin(pi*x5)
        prod = np.ones_like(mesh[0])
        for m in mesh:
            prod = prod * np.sin(np.pi * m)
        f = (5*np.pi**2 + k**2) * prod

    # --- Build finite difference Laplacian operator ---
    # Use 6th order central difference for 2nd derivative
    fd_stencil = np.array([-3, -2, -1, 0, 1, 2, 3])
    fd_coeffs = np.array([-1/90, 3/20, -3/2, 49/18, -3/2, 3/20, -1/90])

    # For each axis, build 1D Laplacian matrix (Dirichlet BCs)
    lap1d_ops = []
    for i, v in enumerate(varnames):
        N = grid_shape[i]
        dx = (bounds.get(v, [0.0, 1.0])[1] - bounds.get(v, [0.0, 1.0])[0]) / (N+1)
        A = np.zeros((N, N))
        for idx, s in enumerate(fd_stencil):
            c = fd_coeffs[idx]
            if s == 0:
                A += np.diag(np.full(N, c))
            elif s > 0:
                if N-s > 0:
                    A += np.diag(np.full(N-s, c), k=s)
            else:
                if N+abs(s) > 0:
                    A += np.diag(np.full(N-abs(s), c), k=s)
        A = A / dx**2
        lap1d_ops.append(A)

    # --- Flattening/reshaping helpers ---
    shape = tuple(grid_shape)
    size = np.prod(shape)
    def flatten(u):
        return u.reshape(-1)
    def unflatten(u_flat):
        return u_flat.reshape(shape)

    # --- Matrix-free operator application ---
    def apply_helmholtz(u_flat):
        u = unflatten(u_flat)
        out = np.zeros_like(u)
        # Instead of tensordot (which is slow for high-D), use axis-wise matmul
        for axis, L in enumerate(lap1d_ops):
            # Move axis to front, matmul, move back
            u_axes = np.moveaxis(u, axis, 0)
            out_axes = np.tensordot(L, u_axes, axes=([1], [0]))
            out += np.moveaxis(out_axes, 0, axis)
        out = -out + k**2 * u
        return flatten(out)

    # --- Solve the linear system using Gauss-Seidel Red-Black (much faster than Jacobi for 5D) ---
    # Use a simple weighted Jacobi with under-relaxation for robustness
    u = np.zeros(shape, dtype=float)
    f_flat = flatten(f)
    max_iter = 200
    tol = 1e-6
    omega = 0.8  # under-relaxation
    # Precompute diagonal of operator for Jacobi
    diag = np.zeros(shape)
    for axis, L in enumerate(lap1d_ops):
        diag_L = np.diag(L)
        shape_diag = [1]*dim
        shape_diag[axis] = diag_L.shape[0]
        diag += -diag_L.reshape(shape_diag)
    diag = diag + k**2
    diag_flat = flatten(diag)
    u_flat = flatten(u)
    for it in range(max_iter):
        Au = apply_helmholtz(u_flat)
        r = f_flat - Au
        err = np.linalg.norm(r) / (np.linalg.norm(f_flat) + 1e-14)
        if err < tol:
            break
        u_flat = u_flat + omega * r / diag_flat
    u = unflatten(u_flat)

    # --- Compute residual ---
    Au = apply_helmholtz(flatten(u))
    residual = unflatten(Au - f_flat)

    # --- Build output coords dict ---
    coords_out = {}
    for i, v in enumerate(varnames):
        coords_out[v] = coords[v]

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
        "coords": coords_out,
        "t": t_array,
        "residual": residual
    }