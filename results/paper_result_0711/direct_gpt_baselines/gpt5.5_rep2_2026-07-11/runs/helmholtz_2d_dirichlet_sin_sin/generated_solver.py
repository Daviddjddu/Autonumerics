import numpy as np


def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference solver for the 2D Dirichlet Helmholtz problem

        -(u_xx + u_yy) + k^2 u = f(x, y)

    on a rectangular domain.  For homogeneous/nonhomogeneous Dirichlet data,
    the interior finite-difference system is solved directly by diagonalizing
    the 5-point Laplacian with a sine basis.
    """

    def _get_bounds(spec):
        dom = spec.get("domain", {})
        bounds = dom.get("bounds", {})
        if "x" in bounds:
            xmin, xmax = bounds["x"]
        else:
            xmin, xmax = dom.get("x_min", 0.0), dom.get("x_max", 1.0)

        if "y" in bounds:
            ymin, ymax = bounds["y"]
        else:
            ymin, ymax = dom.get("y_min", 0.0), dom.get("y_max", 1.0)

        return float(xmin), float(xmax), float(ymin), float(ymax)

    def _choose_grid(spec, plan_dict):
        nx = ny = None

        if isinstance(plan_dict, dict):
            grid = plan_dict.get("grid", None)
            if isinstance(grid, dict):
                nx = grid.get("nx", grid.get("Nx", grid.get("n_x", None)))
                ny = grid.get("ny", grid.get("Ny", grid.get("n_y", None)))

            if nx is None:
                nx = plan_dict.get("nx", plan_dict.get("Nx", plan_dict.get("n_x", None)))
            if ny is None:
                ny = plan_dict.get("ny", plan_dict.get("Ny", plan_dict.get("n_y", None)))

            n = plan_dict.get("n", plan_dict.get("N", None))
            if nx is None and n is not None:
                nx = n
            if ny is None and n is not None:
                ny = n

        if nx is None:
            nx = 129
        if ny is None:
            ny = 129

        nx = max(5, int(nx))
        ny = max(5, int(ny))
        return nx, ny

    def _source_expression(spec):
        src = spec.get("source_terms", {})
        forcing = spec.get("forcing", {})

        if isinstance(src, dict):
            if "f_expression" in src:
                return src["f_expression"]
            if "f(x, y)" in src:
                return src["f(x, y)"]
            for key, val in src.items():
                if isinstance(val, str):
                    return val

        if isinstance(forcing, dict):
            if "f_expression" in forcing:
                return forcing["f_expression"]
            for key, val in forcing.items():
                if isinstance(val, str):
                    return val

        return "0.0"

    def _safe_eval_expr(expr, X, Y, params):
        local_dict = {
            "np": np,
            "x": X,
            "y": Y,
            "X": X,
            "Y": Y,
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
        for key, val in params.items():
            local_dict[key] = val

        if callable(expr):
            val = expr(X, Y)
        elif isinstance(expr, str):
            val = eval(expr, {"__builtins__": {}}, local_dict)
        else:
            val = expr

        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            arr = np.full_like(X, float(arr), dtype=float)
        else:
            arr = np.broadcast_to(arr, X.shape).astype(float, copy=False)
        return arr

    def _dirichlet_value_array(spec, X, Y, params):
        bc = spec.get("boundary_conditions", {})
        values = bc.get("values", 0.0) if isinstance(bc, dict) else 0.0

        if isinstance(values, dict):
            val = values.get("u", 0.0)
        else:
            val = values

        if callable(val):
            out = val(X, Y)
        elif isinstance(val, str):
            out = _safe_eval_expr(val, X, Y, params)
        else:
            out = val

        arr = np.asarray(out, dtype=float)
        if arr.shape == ():
            arr = np.full_like(X, float(arr), dtype=float)
        else:
            arr = np.broadcast_to(arr, X.shape).astype(float, copy=False)
        return arr

    xmin, xmax, ymin, ymax = _get_bounds(pde_spec)
    nx, ny = _choose_grid(pde_spec, plan)

    x = np.linspace(xmin, xmax, nx)
    y = np.linspace(ymin, ymax, ny)
    hx = (xmax - xmin) / (nx - 1)
    hy = (ymax - ymin) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    params = dict(pde_spec.get("parameters", {}))
    k = float(params.get("k", params.get("kappa", 0.0)))
    k2 = k * k

    f_expr = _source_expression(pde_spec)
    f = _safe_eval_expr(f_expr, X, Y, params)

    g = _dirichlet_value_array(pde_spec, X, Y, params)

    u = np.zeros((nx, ny), dtype=float)

    u[0, :] = g[0, :]
    u[-1, :] = g[-1, :]
    u[:, 0] = g[:, 0]
    u[:, -1] = g[:, -1]

    nxi = nx - 2
    nyi = ny - 2

    rhs = f[1:-1, 1:-1].copy()

    rhs[0, :] += u[0, 1:-1] / hx**2
    rhs[-1, :] += u[-1, 1:-1] / hx**2
    rhs[:, 0] += u[1:-1, 0] / hy**2
    rhs[:, -1] += u[1:-1, -1] / hy**2

    ix = np.arange(1, nxi + 1, dtype=float)
    px = np.arange(1, nxi + 1, dtype=float)
    iy = np.arange(1, nyi + 1, dtype=float)
    py = np.arange(1, nyi + 1, dtype=float)

    Sx = np.sin(np.pi * np.outer(ix, px) / (nxi + 1))
    Sy = np.sin(np.pi * np.outer(iy, py) / (nyi + 1))

    Qx = np.sqrt(2.0 / (nxi + 1)) * Sx
    Qy = np.sqrt(2.0 / (nyi + 1)) * Sy

    lam_x = 4.0 / hx**2 * np.sin(np.pi * px / (2.0 * (nxi + 1)))**2
    lam_y = 4.0 / hy**2 * np.sin(np.pi * py / (2.0 * (nyi + 1)))**2

    rhs_hat = Qx.T @ rhs @ Qy
    denom = lam_x[:, None] + lam_y[None, :] + k2
    u_hat = rhs_hat / denom
    u[1:-1, 1:-1] = Qx @ u_hat @ Qy.T

    residual = np.zeros_like(u)

    lap = (
        (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / hx**2
        + (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) / hy**2
    )
    residual[1:-1, 1:-1] = -lap + k2 * u[1:-1, 1:-1] - f[1:-1, 1:-1]

    residual[0, :] = u[0, :] - g[0, :]
    residual[-1, :] = u[-1, :] - g[-1, :]
    residual[:, 0] = u[:, 0] - g[:, 0]
    residual[:, -1] = u[:, -1] - g[:, -1]

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
        },
        "residual": residual,
    }
