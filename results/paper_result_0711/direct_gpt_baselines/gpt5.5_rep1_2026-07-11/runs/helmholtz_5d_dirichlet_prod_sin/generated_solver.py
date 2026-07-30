import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the supplied 5D homogeneous-Dirichlet Helmholtz problem.

    Solves
        -Delta u + k^2 u = f
    on a rectangular box using a tensor-product sine spectral collocation method.
    """
    if plan is None:
        plan = {}

    variables = pde_spec.get("spatial_variables", None)
    if variables is None:
        dim = int(pde_spec.get("spatial_dimension", pde_spec.get("dimension", 5)))
        variables = [f"x{i+1}" for i in range(dim)]
    dim = len(variables)

    domain = pde_spec.get("domain", {})
    bounds_dict = domain.get("bounds", {})
    bounds = []
    for v in variables:
        if v in bounds_dict:
            a, b = bounds_dict[v]
        else:
            a = domain.get(f"{v}_min", 0.0)
            b = domain.get(f"{v}_max", 1.0)
        bounds.append((float(a), float(b)))

    params = dict(pde_spec.get("parameters", {}))
    k = float(params.get("k", 0.0))

    def _choose_n_interior():
        for key in ("n_interior", "interior_points", "N_interior", "n"):
            if key in plan:
                val = plan[key]
                if np.isscalar(val):
                    return [int(val)] * dim
                return [int(x) for x in val]
        if "grid_shape" in plan:
            gs = plan["grid_shape"]
            if np.isscalar(gs):
                return [max(1, int(gs) - 2)] * dim
            return [max(1, int(x) - 2) for x in gs]
        return [15] * dim

    n_int = _choose_n_interior()
    if len(n_int) != dim:
        if len(n_int) == 1:
            n_int = n_int * dim
        else:
            raise ValueError("Interior grid specification has wrong dimension.")
    n_int = [max(1, int(n)) for n in n_int]

    coords_1d = {}
    interior_coords = {}
    h = []
    for v, n, (a, b) in zip(variables, n_int, bounds):
        x_full = np.linspace(a, b, n + 2, dtype=float)
        coords_1d[v] = x_full
        interior_coords[v] = x_full[1:-1]
        h.append((b - a) / (n + 1))

    source_terms = pde_spec.get("source_terms", {}) or {}
    forcing_term = pde_spec.get("forcing_term", {}) or {}

    expr = None
    if isinstance(source_terms, dict):
        expr = source_terms.get("expression", None)
        if expr is None:
            f_candidate = source_terms.get("f", None)
            if isinstance(f_candidate, str) and "u" not in f_candidate:
                expr = f_candidate
    if expr is None and isinstance(forcing_term, dict):
        expr = forcing_term.get("expression", None)
    if expr is None:
        expr = "0.0"

    local_env = {
        "np": np,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "log": np.log,
        "abs": np.abs,
    }
    local_env.update(params)

    interior_shape = tuple(n_int)
    for ax, v in enumerate(variables):
        shape = [1] * dim
        shape[ax] = n_int[ax]
        local_env[v] = interior_coords[v].reshape(shape)

    f_int = eval(expr, {"__builtins__": {}}, local_env)
    f_int = np.asarray(f_int, dtype=float)
    if f_int.shape == ():
        f_int = np.full(interior_shape, float(f_int), dtype=float)
    else:
        f_int = np.broadcast_to(f_int, interior_shape).astype(float, copy=True)

    sine_mats = []
    eigs = []
    for ax, (n, (a, b)) in enumerate(zip(n_int, bounds)):
        L = b - a
        j = np.arange(1, n + 1, dtype=float)[:, None]
        m = np.arange(1, n + 1, dtype=float)[None, :]
        Q = np.sqrt(2.0 / (n + 1.0)) * np.sin(np.pi * j * m / (n + 1.0))
        sine_mats.append(Q)
        modes = np.arange(1, n + 1, dtype=float)
        eigs.append((modes * np.pi / L) ** 2)

    def _apply_matrix_axis(arr, mat, axis):
        out = np.tensordot(mat, arr, axes=(1, axis))
        return np.moveaxis(out, 0, axis)

    f_hat = f_int
    for ax, Q in enumerate(sine_mats):
        f_hat = _apply_matrix_axis(f_hat, Q.T, ax)

    denom = np.full(interior_shape, k * k, dtype=float)
    for ax, lam in enumerate(eigs):
        shape = [1] * dim
        shape[ax] = len(lam)
        denom = denom + lam.reshape(shape)

    u_hat = f_hat / denom

    u_int = u_hat
    for ax, Q in enumerate(sine_mats):
        u_int = _apply_matrix_axis(u_int, Q, ax)

    full_shape = tuple(n + 2 for n in n_int)
    u = np.zeros(full_shape, dtype=float)
    interior_slice = tuple(slice(1, -1) for _ in range(dim))
    u[interior_slice] = u_int

    bc = pde_spec.get("boundary_conditions", {}) or {}
    bc_values = bc.get("values", {}) if isinstance(bc, dict) else {}
    bc_u = "0"
    if isinstance(bc_values, dict):
        bc_u = bc_values.get("u", "0")

    def _eval_bc_value(expr_bc, fixed_axis=None, fixed_value=None):
        if not isinstance(expr_bc, str):
            return float(expr_bc)
        env = dict(local_env)
        for ax, v in enumerate(variables):
            shape = [1] * dim
            shape[ax] = full_shape[ax]
            arr = coords_1d[v].reshape(shape)
            if fixed_axis is not None and ax == fixed_axis:
                arr = np.asarray(fixed_value, dtype=float)
            env[v] = arr
        return eval(expr_bc, {"__builtins__": {}}, env)

    if str(bc_u).strip() not in ("0", "0.0"):
        for ax, v in enumerate(variables):
            for side_index, xval in ((0, coords_1d[v][0]), (-1, coords_1d[v][-1])):
                sl = [slice(None)] * dim
                sl[ax] = side_index
                val = _eval_bc_value(bc_u, ax, xval)
                u[tuple(sl)] = np.broadcast_to(val, tuple(full_shape[i] for i in range(dim) if i != ax))

    op_hat = denom * u_hat
    op_int = op_hat
    for ax, Q in enumerate(sine_mats):
        op_int = _apply_matrix_axis(op_int, Q, ax)

    residual = np.zeros_like(u)
    residual[interior_slice] = op_int - f_int

    for ax in range(dim):
        for side_index in (0, -1):
            sl = [slice(None)] * dim
            sl[ax] = side_index
            if str(bc_u).strip() in ("0", "0.0"):
                residual[tuple(sl)] = u[tuple(sl)]
            else:
                v = variables[ax]
                xval = coords_1d[v][side_index]
                val = _eval_bc_value(bc_u, ax, xval)
                residual[tuple(sl)] = u[tuple(sl)] - np.broadcast_to(
                    val, tuple(full_shape[i] for i in range(dim) if i != ax)
                )

    return {
        "u": u,
        "coords": coords_1d,
        "residual": residual,
    }
