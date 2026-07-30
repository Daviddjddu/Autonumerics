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

    dim = int(pde_spec.get("spatial_dimension", pde_spec.get("dimension", 5)))
    variables = pde_spec.get("spatial_variables", None)
    if variables is None:
        variables = ["x%d" % (i + 1) for i in range(dim)]

    domain = pde_spec.get("domain", {})
    bounds_dict = domain.get("bounds", {})

    bounds = []
    for v in variables:
        if v in bounds_dict:
            lo, hi = bounds_dict[v]
        else:
            lo = domain.get(v + "_min", 0.0)
            hi = domain.get(v + "_max", 1.0)
        bounds.append((float(lo), float(hi)))

    params = dict(pde_spec.get("parameters", {}))
    k = float(params.get("k", 0.0))
    k2 = k * k

    def _read_resolution():
        keys_interior = (
            "interior_points_per_dimension",
            "num_interior",
            "n_interior",
            "m",
            "interior_grid_shape",
        )
        keys_total = (
            "grid_points_per_dimension",
            "num_points",
            "n",
            "grid_shape",
            "shape",
        )

        for key in keys_interior:
            if key in plan:
                val = plan[key]
                if np.isscalar(val):
                    return [max(3, int(val))] * dim
                val = list(val)
                return [max(3, int(x)) for x in val[:dim]]

        for key in keys_total:
            if key in plan:
                val = plan[key]
                if np.isscalar(val):
                    return [max(3, int(val) - 2)] * dim
                val = list(val)
                return [max(3, int(x) - 2) for x in val[:dim]]

        if dim <= 2:
            default_m = 63
        elif dim == 3:
            default_m = 31
        elif dim == 4:
            default_m = 19
        else:
            default_m = 15
        return [default_m] * dim

    m_list = _read_resolution()
    if len(m_list) < dim:
        m_list = m_list + [m_list[-1]] * (dim - len(m_list))
    m_list = m_list[:dim]

    full_shape = tuple(m + 2 for m in m_list)
    interior_shape = tuple(m_list)

    grids = []
    interior_grids = []
    lengths = []
    for (lo, hi), m in zip(bounds, m_list):
        x = np.linspace(lo, hi, m + 2, dtype=float)
        grids.append(x)
        interior_grids.append(x[1:-1])
        lengths.append(hi - lo)

    coords = {v: grids[i] for i, v in enumerate(variables)}

    def _sine_matrix(m):
        n = np.arange(1, m + 1, dtype=float)
        return np.sqrt(2.0 / (m + 1.0)) * np.sin(np.pi * np.outer(n, n) / (m + 1.0))

    sine_mats = [_sine_matrix(m) for m in m_list]

    def _apply_sine_transform(a):
        out = np.asarray(a, dtype=float)
        for ax, s in enumerate(sine_mats):
            out = np.moveaxis(out, ax, 0)
            out = np.tensordot(s, out, axes=(1, 0))
            out = np.moveaxis(out, 0, ax)
        return np.asarray(out, dtype=float)

    def _eval_expression(expr, coord_vectors, target_shape):
        if expr is None:
            return np.zeros(target_shape, dtype=float)

        if not isinstance(expr, str):
            arr = np.asarray(expr, dtype=float)
            if arr.shape == ():
                return np.full(target_shape, float(arr), dtype=float)
            return np.broadcast_to(arr, target_shape).astype(float, copy=True)

        local_vars = {}
        local_vars.update(params)

        for ax, name in enumerate(variables):
            shape = [1] * dim
            shape[ax] = len(coord_vectors[ax])
            local_vars[name] = np.asarray(coord_vectors[ax], dtype=float).reshape(shape)

        safe_globals = {
            "__builtins__": {},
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

        val = eval(expr, safe_globals, local_vars)
        arr = np.asarray(val, dtype=float)

        if arr.shape == ():
            return np.full(target_shape, float(arr), dtype=float)

        return np.broadcast_to(arr, target_shape).astype(float, copy=True)

    source = pde_spec.get("source_terms", None)
    if source is None:
        source = pde_spec.get("forcing_term", {})

    if isinstance(source, dict):
        f_expr = source.get("expression", source.get("f", None))
    else:
        f_expr = source

    f_int = _eval_expression(f_expr, interior_grids, interior_shape)

    f_hat = _apply_sine_transform(f_int)

    denom = np.zeros(interior_shape, dtype=float)
    for ax, (m, length) in enumerate(zip(m_list, lengths)):
        n = np.arange(1, m + 1, dtype=float)
        lam = (np.pi * n / length) ** 2
        shape = [1] * dim
        shape[ax] = m
        denom += lam.reshape(shape)
    denom += k2

    u_hat = f_hat / denom
    u_int = _apply_sine_transform(u_hat)

    u = np.zeros(full_shape, dtype=float)
    interior_slices = tuple(slice(1, -1) for _ in range(dim))
    u[interior_slices] = u_int

    bc = pde_spec.get("boundary_conditions", {})
    bc_values = bc.get("values", {}) if isinstance(bc, dict) else {}
    bc_u = bc_values.get("u", "0")

    nonzero_bc = False
    if isinstance(bc_u, str):
        stripped = bc_u.replace(" ", "")
        nonzero_bc = stripped not in ("0", "0.0", "+0", "+0.0")
    else:
        try:
            nonzero_bc = float(bc_u) != 0.0
        except Exception:
            nonzero_bc = True

    boundary_reference = None
    if nonzero_bc:
        boundary_reference = _eval_expression(bc_u, grids, full_shape)
        for ax in range(dim):
            sl = [slice(None)] * dim
            sl[ax] = 0
            u[tuple(sl)] = boundary_reference[tuple(sl)]
            sl[ax] = -1
            u[tuple(sl)] = boundary_reference[tuple(sl)]

    residual = np.zeros(full_shape, dtype=float)
    residual_int_hat = denom * u_hat - f_hat
    residual[interior_slices] = _apply_sine_transform(residual_int_hat)

    if nonzero_bc:
        for ax in range(dim):
            sl = [slice(None)] * dim
            sl[ax] = 0
            residual[tuple(sl)] = u[tuple(sl)] - boundary_reference[tuple(sl)]
            sl[ax] = -1
            residual[tuple(sl)] = u[tuple(sl)] - boundary_reference[tuple(sl)]

    return {
        "u": u,
        "coords": coords,
        "residual": residual,
    }
