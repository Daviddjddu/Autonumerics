import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference/sine-transform solver for the supplied
    homogeneous-Dirichlet Helmholtz problem

        -Delta u + k^2 u = f

    on a rectangular box.

    Returns:
        {
            "u": ndarray on full grid including boundaries,
            "coords": dict of 1D coordinate arrays,
            "residual": ndarray with same shape as u
        }
    """

    def _get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def _safe_eval(expr, local_vars):
        env = {
            "np": np,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "log": np.log,
            "abs": np.abs,
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        env.update(pde_spec.get("parameters", {}))
        env.update(local_vars)
        return eval(expr, {"__builtins__": {}}, env)

    def _apply_matrix_axis(a, mat, axis):
        y = np.tensordot(a, mat, axes=([axis], [0]))
        return np.moveaxis(y, -1, axis)

    dim = int(pde_spec.get("spatial_dimension", pde_spec.get("dimension", 5)))
    spatial_vars = pde_spec.get("spatial_variables", None)
    if spatial_vars is None:
        spatial_vars = ["x%d" % (i + 1) for i in range(dim)]

    bounds_dict = pde_spec.get("domain", {}).get("bounds", {})
    bounds = []
    for v in spatial_vars:
        if v in bounds_dict:
            lo, hi = bounds_dict[v]
        else:
            lo = pde_spec.get("domain", {}).get(v + "_min", 0.0)
            hi = pde_spec.get("domain", {}).get(v + "_max", 1.0)
        bounds.append((float(lo), float(hi)))

    grid_spec = {}
    if isinstance(plan, dict):
        grid_spec = plan.get("grid", {}) or plan.get("discretization", {}) or {}

    if "interior_points_per_dim" in grid_spec:
        n_interior = int(grid_spec["interior_points_per_dim"])
    elif "n_interior" in grid_spec:
        n_interior = int(grid_spec["n_interior"])
    elif "points_per_dim" in grid_spec:
        n_interior = max(3, int(grid_spec["points_per_dim"]) - 2)
    elif "N" in grid_spec:
        n_interior = max(3, int(grid_spec["N"]) - 2)
    else:
        n_interior = 17

    n_interior = max(3, n_interior)
    n_full = n_interior + 2
    shape_int = (n_interior,) * dim
    shape_full = (n_full,) * dim

    coords_1d = {}
    interior_coords_1d = {}
    hs = []
    for i, v in enumerate(spatial_vars):
        lo, hi = bounds[i]
        x = np.linspace(lo, hi, n_full, dtype=float)
        coords_1d[v] = x
        interior_coords_1d[v] = x[1:-1]
        hs.append((hi - lo) / (n_full - 1))
    hs = np.asarray(hs, dtype=float)

    mesh_int_sparse = np.meshgrid(
        *[interior_coords_1d[v] for v in spatial_vars],
        indexing="ij",
        sparse=True
    )
    local_int = {v: mesh_int_sparse[i] for i, v in enumerate(spatial_vars)}

    forcing_expr = None
    if "forcing_term" in pde_spec and isinstance(pde_spec["forcing_term"], dict):
        forcing_expr = pde_spec["forcing_term"].get("expression", None)
    if forcing_expr is None and "source_terms" in pde_spec and isinstance(pde_spec["source_terms"], dict):
        forcing_expr = pde_spec["source_terms"].get("expression", None)
    if forcing_expr is None and "source_terms" in pde_spec and isinstance(pde_spec["source_terms"], dict):
        forcing_expr = pde_spec["source_terms"].get("f", None)
    if forcing_expr is None:
        forcing_expr = "0"

    f_int = _safe_eval(forcing_expr, local_int)
    if np.isscalar(f_int):
        f_int = np.full(shape_int, float(f_int), dtype=float)
    else:
        f_int = np.broadcast_to(f_int, shape_int).astype(float, copy=True)

    k = float(_get_param("k", 0.0))
    k2 = k * k

    sine_mats = []
    eig_1d = []
    for ax in range(dim):
        j = np.arange(1, n_interior + 1, dtype=float)
        m = np.arange(1, n_interior + 1, dtype=float)
        S = np.sin(np.pi * np.outer(j, m) / (n_interior + 1.0))
        sine_mats.append(S)
        eig = 4.0 / (hs[ax] * hs[ax]) * np.sin(np.pi * m / (2.0 * (n_interior + 1.0))) ** 2
        eig_1d.append(eig)

    f_hat = f_int.copy()
    for ax in range(dim):
        f_hat = _apply_matrix_axis(f_hat, sine_mats[ax], ax)

    denom = k2
    for ax in range(dim):
        shape = [1] * dim
        shape[ax] = n_interior
        denom = denom + eig_1d[ax].reshape(shape)

    u_hat = f_hat / denom

    u_int = u_hat
    inv_scale = 1.0
    for ax in range(dim):
        u_int = _apply_matrix_axis(u_int, sine_mats[ax], ax)
        inv_scale *= 2.0 / (n_interior + 1.0)
    u_int = inv_scale * u_int

    u = np.zeros(shape_full, dtype=float)
    interior_slice = (slice(1, -1),) * dim
    u[interior_slice] = u_int

    residual = np.zeros_like(u)

    mesh_full_sparse = np.meshgrid(
        *[coords_1d[v] for v in spatial_vars],
        indexing="ij",
        sparse=True
    )
    local_full = {v: mesh_full_sparse[i] for i, v in enumerate(spatial_vars)}
    f_full = _safe_eval(forcing_expr, local_full)
    if np.isscalar(f_full):
        f_full = np.full(shape_full, float(f_full), dtype=float)
    else:
        f_full = np.broadcast_to(f_full, shape_full).astype(float, copy=False)

    res_int = k2 * u[interior_slice] - f_full[interior_slice]
    for ax in range(dim):
        center = [slice(1, -1)] * dim
        minus = [slice(1, -1)] * dim
        plus = [slice(1, -1)] * dim
        minus[ax] = slice(0, -2)
        plus[ax] = slice(2, None)
        res_int = res_int + (
            2.0 * u[tuple(center)] - u[tuple(minus)] - u[tuple(plus)]
        ) / (hs[ax] * hs[ax])
    residual[interior_slice] = res_int

    bc = pde_spec.get("boundary_conditions", {})
    bc_value_expr = "0"
    if isinstance(bc, dict):
        vals = bc.get("values", {})
        if isinstance(vals, dict):
            bc_value_expr = vals.get("u", "0")

    boundary_mask = np.ones(shape_full, dtype=bool)
    boundary_mask[interior_slice] = False
    try:
        g_full = _safe_eval(bc_value_expr, local_full)
        if np.isscalar(g_full):
            residual[boundary_mask] = u[boundary_mask] - float(g_full)
        else:
            g_full = np.broadcast_to(g_full, shape_full)
            residual[boundary_mask] = u[boundary_mask] - g_full[boundary_mask]
    except Exception:
        residual[boundary_mask] = u[boundary_mask]

    coords = {v: coords_1d[v] for v in spatial_vars}

    return {
        "u": u,
        "coords": coords,
        "residual": residual
    }
