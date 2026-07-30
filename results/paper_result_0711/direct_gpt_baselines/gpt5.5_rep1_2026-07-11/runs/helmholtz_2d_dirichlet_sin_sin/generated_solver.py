import numpy as np

def solve_pde(pde_spec, plan):
    def _get_bounds(spec):
        dom = spec.get("domain", {}) if isinstance(spec, dict) else {}
        bounds = dom.get("bounds", {}) if isinstance(dom, dict) else {}
        xmin = bounds.get("x", [dom.get("x_min", 0.0), dom.get("x_max", 1.0)])[0]
        xmax = bounds.get("x", [dom.get("x_min", 0.0), dom.get("x_max", 1.0)])[1]
        ymin = bounds.get("y", [dom.get("y_min", 0.0), dom.get("y_max", 1.0)])[0]
        ymax = bounds.get("y", [dom.get("y_min", 0.0), dom.get("y_max", 1.0)])[1]
        return float(xmin), float(xmax), float(ymin), float(ymax)

    def _choose_grid(spec, plan):
        nx = ny = None
        if isinstance(plan, dict):
            for key in ("nx", "Nx", "n_x"):
                if key in plan:
                    nx = int(plan[key])
            for key in ("ny", "Ny", "n_y"):
                if key in plan:
                    ny = int(plan[key])
            grid = plan.get("grid", None)
            if isinstance(grid, dict):
                for key in ("nx", "Nx", "n_x"):
                    if key in grid:
                        nx = int(grid[key])
                for key in ("ny", "Ny", "n_y"):
                    if key in grid:
                        ny = int(grid[key])
            resolution = plan.get("resolution", None)
            if resolution is not None and nx is None and ny is None:
                if isinstance(resolution, (list, tuple)) and len(resolution) >= 2:
                    nx, ny = int(resolution[0]), int(resolution[1])
                else:
                    nx = ny = int(resolution)
        if nx is None:
            nx = 129
        if ny is None:
            ny = nx
        nx = max(5, int(nx))
        ny = max(5, int(ny))
        return nx, ny

    def _safe_eval_expression(expr, X, Y, params):
        namespace = {
            "np": np,
            "numpy": np,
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
        namespace.update(params)
        val = eval(expr, {"__builtins__": {}}, namespace)
        if np.isscalar(val):
            return np.full_like(X, float(val), dtype=float)
        return np.asarray(val, dtype=float)

    def _source_array(spec, X, Y, params):
        source_terms = spec.get("source_terms", {}) if isinstance(spec, dict) else {}
        forcing = spec.get("forcing", {}) if isinstance(spec, dict) else {}
        expr = None
        if isinstance(source_terms, dict):
            for key in ("f_expression", "f(x, y)", "f(x,y)", "f"):
                if key in source_terms:
                    expr = source_terms[key]
                    break
        if expr is None and isinstance(forcing, dict):
            for key in ("f_expression", "f(x, y)", "f(x,y)", "f"):
                if key in forcing:
                    expr = forcing[key]
                    break
        if expr is None:
            return np.zeros_like(X, dtype=float)
        if callable(expr):
            return np.asarray(expr(X, Y), dtype=float)
        return _safe_eval_expression(str(expr), X, Y, params)

    def _boundary_values(spec, X, Y, params):
        bc = spec.get("boundary_conditions", {}) if isinstance(spec, dict) else {}
        values = bc.get("values", {}) if isinstance(bc, dict) else {}
        val = 0.0
        if isinstance(values, dict) and "u" in values:
            val = values["u"]
        elif "value" in bc:
            val = bc["value"]
        if callable(val):
            out = np.asarray(val(X, Y), dtype=float)
        elif isinstance(val, str):
            out = _safe_eval_expression(val, X, Y, params)
        else:
            out = np.full_like(X, float(val), dtype=float)
        return out

    def _sine_matrix(n):
        i = np.arange(1, n + 1, dtype=float)[:, None]
        j = np.arange(1, n + 1, dtype=float)[None, :]
        return np.sqrt(2.0 / (n + 1.0)) * np.sin(np.pi * i * j / (n + 1.0))

    params = dict(pde_spec.get("parameters", {}) if isinstance(pde_spec, dict) else {})
    k = float(params.get("k", params.get("kappa", 0.0)))

    xmin, xmax, ymin, ymax = _get_bounds(pde_spec)
    nx, ny = _choose_grid(pde_spec, plan)

    x = np.linspace(xmin, xmax, nx)
    y = np.linspace(ymin, ymax, ny)
    hx = (xmax - xmin) / (nx - 1)
    hy = (ymax - ymin) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="ij")
    f = _source_array(pde_spec, X, Y, params)
    g = _boundary_values(pde_spec, X, Y, params)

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

    Sx = _sine_matrix(nxi)
    Sy = _sine_matrix(nyi)

    fhat = Sx.T @ rhs @ Sy

    px = np.arange(1, nxi + 1, dtype=float)
    py = np.arange(1, nyi + 1, dtype=float)
    lam_x = 4.0 / hx**2 * np.sin(np.pi * px / (2.0 * (nxi + 1.0)))**2
    lam_y = 4.0 / hy**2 * np.sin(np.pi * py / (2.0 * (nyi + 1.0)))**2
    denom = lam_x[:, None] + lam_y[None, :] + k**2

    uhat = fhat / denom
    u[1:-1, 1:-1] = Sx @ uhat @ Sy.T

    residual = np.zeros_like(u)
    uxx = (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / hx**2
    uyy = (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) / hy**2
    residual[1:-1, 1:-1] = -(uxx + uyy) + k**2 * u[1:-1, 1:-1] - f[1:-1, 1:-1]

    residual[0, :] = u[0, :] - g[0, :]
    residual[-1, :] = u[-1, :] - g[-1, :]
    residual[:, 0] = u[:, 0] - g[:, 0]
    residual[:, -1] = u[:, -1] - g[:, -1]

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
            "X": X,
            "Y": Y,
        },
        "residual": residual,
    }
