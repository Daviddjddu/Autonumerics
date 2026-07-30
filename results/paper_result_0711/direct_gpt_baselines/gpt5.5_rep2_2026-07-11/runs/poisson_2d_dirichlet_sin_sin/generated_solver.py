import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference sine-diagonalization solver for
        -(u_xx + u_yy) = f(x,y)
    on a rectangle with Dirichlet boundary conditions.

    Returns:
        {
            "u": ndarray of shape (nx, ny),
            "coords": {"x": x, "y": y},
            "residual": ndarray of shape (nx, ny)
        }
    """

    def _get_bounds(spec):
        domain = spec.get("domain", {}) if isinstance(spec, dict) else {}
        bounds = domain.get("bounds", {})
        x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
        y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
        return float(x0), float(x1), float(y0), float(y1)

    def _safe_eval(expr, x, y):
        if expr is None:
            return np.zeros_like(x, dtype=float)
        if isinstance(expr, (int, float, np.number)):
            return np.full_like(x, float(expr), dtype=float)

        local_dict = {
            "np": np,
            "numpy": np,
            "x": x,
            "y": y,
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
            "where": np.where,
        }
        val = eval(str(expr), {"__builtins__": {}}, local_dict)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            arr = np.full_like(x, float(arr), dtype=float)
        else:
            arr = np.broadcast_to(arr, x.shape).astype(float, copy=False)
        return arr

    def _extract_source(spec):
        src = spec.get("source_terms", {}) if isinstance(spec, dict) else {}
        if isinstance(src, dict):
            for key in ("f(x,y)", "f", "source", "forcing", "rhs"):
                if key in src:
                    return src[key]
            if len(src) > 0:
                return next(iter(src.values()))
        elif src is not None:
            return src
        return 0.0

    def _extract_dirichlet_value(spec):
        bc = spec.get("boundary_conditions", {}) if isinstance(spec, dict) else {}
        vals = bc.get("values", {}) if isinstance(bc, dict) else {}
        if isinstance(vals, dict) and len(vals) > 0:
            return next(iter(vals.values()))
        if vals not in ({}, None):
            return vals
        return 0.0

    def _planned_grid_size(plan_obj):
        default_n = 257
        if not isinstance(plan_obj, dict):
            return default_n, default_n

        candidates = []
        for container_key in ("grid", "space", "spatial_grid", "discretization", "numerics"):
            obj = plan_obj.get(container_key, None)
            if isinstance(obj, dict):
                candidates.append(obj)
        candidates.append(plan_obj)

        nx = ny = None
        for obj in candidates:
            for k in ("nx", "n_x", "num_x", "x_points", "Nx"):
                if k in obj:
                    nx = int(obj[k])
                    break
            for k in ("ny", "n_y", "num_y", "y_points", "Ny"):
                if k in obj:
                    ny = int(obj[k])
                    break
            if "n" in obj and nx is None and ny is None:
                nx = ny = int(obj["n"])

        if nx is None:
            nx = default_n
        if ny is None:
            ny = default_n

        nx = max(5, min(int(nx), 513))
        ny = max(5, min(int(ny), 513))
        return nx, ny

    x_min, x_max, y_min, y_max = _get_bounds(pde_spec)

    nx, ny = _planned_grid_size(plan)
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    hx = (x_max - x_min) / (nx - 1)
    hy = (y_max - y_min) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    source_expr = _extract_source(pde_spec)
    F = _safe_eval(source_expr, X, Y)

    bc_expr = _extract_dirichlet_value(pde_spec)
    G = _safe_eval(bc_expr, X, Y)

    u = np.zeros((nx, ny), dtype=float)

    u[0, :] = G[0, :]
    u[-1, :] = G[-1, :]
    u[:, 0] = G[:, 0]
    u[:, -1] = G[:, -1]

    nxi = nx - 2
    nyi = ny - 2

    if nxi > 0 and nyi > 0:
        rhs = F[1:-1, 1:-1].copy()

        rhs[0, :] += u[0, 1:-1] / (hx * hx)
        rhs[-1, :] += u[-1, 1:-1] / (hx * hx)
        rhs[:, 0] += u[1:-1, 0] / (hy * hy)
        rhs[:, -1] += u[1:-1, -1] / (hy * hy)

        ix = np.arange(1, nxi + 1, dtype=float)
        iy = np.arange(1, nyi + 1, dtype=float)
        kx = np.arange(1, nxi + 1, dtype=float)
        ky = np.arange(1, nyi + 1, dtype=float)

        sx = np.sin(np.pi * np.outer(ix, kx) / (nxi + 1.0))
        sy = np.sin(np.pi * np.outer(iy, ky) / (nyi + 1.0))

        lam_x = 4.0 * np.sin(0.5 * np.pi * kx / (nxi + 1.0)) ** 2 / (hx * hx)
        lam_y = 4.0 * np.sin(0.5 * np.pi * ky / (nyi + 1.0)) ** 2 / (hy * hy)

        coeff_norm = (2.0 / (nxi + 1.0)) * (2.0 / (nyi + 1.0))
        rhs_hat = coeff_norm * (sx.T @ rhs @ sy)

        u_hat = rhs_hat / (lam_x[:, None] + lam_y[None, :])
        u[1:-1, 1:-1] = sx @ u_hat @ sy.T

    residual = np.zeros_like(u)

    if nxi > 0 and nyi > 0:
        u_xx = (u[:-2, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[2:, 1:-1]) / (hx * hx)
        u_yy = (u[1:-1, :-2] - 2.0 * u[1:-1, 1:-1] + u[1:-1, 2:]) / (hy * hy)
        residual[1:-1, 1:-1] = -(u_xx + u_yy) - F[1:-1, 1:-1]

    residual[0, :] = u[0, :] - G[0, :]
    residual[-1, :] = u[-1, :] - G[-1, :]
    residual[:, 0] = u[:, 0] - G[:, 0]
    residual[:, -1] = u[:, -1] - G[:, -1]

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
        },
        "residual": residual,
    }
