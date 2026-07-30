import numpy as np

def solve_pde(pde_spec, plan):
    def _domain_bounds(spec, name):
        dom = spec.get("domain", {}) or {}
        bounds = dom.get("bounds", {}) or {}
        if name in bounds and bounds[name] is not None:
            return float(bounds[name][0]), float(bounds[name][1])
        a = dom.get(name + "_min", 0.0)
        b = dom.get(name + "_max", 1.0)
        return float(a), float(b)

    def _find_grid_size(plan_obj, default_n=129):
        nx = ny = None

        def visit(obj):
            nonlocal nx, ny
            if isinstance(obj, dict):
                for k, v in obj.items():
                    lk = str(k).lower()
                    if lk in ("nx", "n_x", "num_x", "grid_x", "x_points"):
                        try:
                            nx = int(v)
                        except Exception:
                            pass
                    elif lk in ("ny", "n_y", "num_y", "grid_y", "y_points"):
                        try:
                            ny = int(v)
                        except Exception:
                            pass
                    elif lk in ("n", "num_points", "grid_points", "resolution"):
                        try:
                            n = int(v)
                            if nx is None:
                                nx = n
                            if ny is None:
                                ny = n
                        except Exception:
                            pass
                    elif lk in ("grid_size", "shape") and isinstance(v, (list, tuple)) and len(v) >= 2:
                        try:
                            nx = int(v[0])
                            ny = int(v[1])
                        except Exception:
                            pass
                    else:
                        visit(v)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    visit(item)

        visit(plan_obj if plan_obj is not None else {})
        if nx is None:
            nx = default_n
        if ny is None:
            ny = default_n
        nx = max(3, int(nx))
        ny = max(3, int(ny))
        return nx, ny

    def _safe_eval(expr, x=None, y=None, t=None, params=None):
        if expr is None:
            return 0.0
        if isinstance(expr, (int, float, np.number)):
            return float(expr)
        params = params or {}
        local = {
            "np": np,
            "x": x,
            "y": y,
            "t": t,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "log": np.log,
            "abs": np.abs,
            "sinh": np.sinh,
            "cosh": np.cosh,
            "tanh": np.tanh,
            "arctan": np.arctan,
            "arcsin": np.arcsin,
            "arccos": np.arccos,
        }
        local.update(params)
        try:
            return eval(str(expr), {"__builtins__": {}}, local)
        except Exception:
            try:
                return float(expr)
            except Exception:
                return 0.0

    def _broadcast_to_length(value, n):
        arr = np.asarray(value, dtype=float)
        if arr.shape == ():
            return np.full(n, float(arr), dtype=float)
        return np.broadcast_to(arr, (n,)).astype(float).copy()

    def _extract_fixed_coordinate(key):
        s = str(key).replace(" ", "")
        if not (s.startswith("u(") and s.endswith(")")):
            return None, None
        inside = s[2:-1]
        parts = inside.split(",")
        if len(parts) != 2:
            return None, None
        a, b = parts[0], parts[1]
        if a == "x" and b != "y":
            try:
                return "y", float(b)
            except Exception:
                return None, None
        if b == "y" and a != "x":
            try:
                return "x", float(a)
            except Exception:
                return None, None
        return None, None

    def _apply_dirichlet_boundaries(u, x, y):
        params = pde_spec.get("parameters", {}) or {}
        bc = pde_spec.get("boundary_conditions", {}) or {}
        values = bc.get("values", {}) or {}

        if not values:
            u[0, :] = 0.0
            u[-1, :] = 0.0
            u[:, 0] = 0.0
            u[:, -1] = 0.0
            return

        xmin, xmax = x[0], x[-1]
        ymin, ymax = y[0], y[-1]
        lx = len(x)
        ly = len(y)

        for key, expr in values.items():
            fixed_var, fixed_val = _extract_fixed_coordinate(key)
            if fixed_var == "y":
                if abs(fixed_val - ymin) <= abs(fixed_val - ymax):
                    row = 0
                    yy = ymin
                else:
                    row = -1
                    yy = ymax
                val = _safe_eval(expr, x=x, y=yy, params=params)
                u[row, :] = _broadcast_to_length(val, lx)
            elif fixed_var == "x":
                if abs(fixed_val - xmin) <= abs(fixed_val - xmax):
                    col = 0
                    xx = xmin
                else:
                    col = -1
                    xx = xmax
                val = _safe_eval(expr, x=xx, y=y, params=params)
                u[:, col] = _broadcast_to_length(val, ly)

    def _boundary_residuals(residual, u, x, y):
        params = pde_spec.get("parameters", {}) or {}
        bc = pde_spec.get("boundary_conditions", {}) or {}
        values = bc.get("values", {}) or {}

        xmin, xmax = x[0], x[-1]
        ymin, ymax = y[0], y[-1]
        lx = len(x)
        ly = len(y)

        if not values:
            residual[0, :] = u[0, :]
            residual[-1, :] = u[-1, :]
            residual[:, 0] = u[:, 0]
            residual[:, -1] = u[:, -1]
            return

        for key, expr in values.items():
            fixed_var, fixed_val = _extract_fixed_coordinate(key)
            if fixed_var == "y":
                if abs(fixed_val - ymin) <= abs(fixed_val - ymax):
                    row = 0
                    yy = ymin
                else:
                    row = -1
                    yy = ymax
                val = _safe_eval(expr, x=x, y=yy, params=params)
                residual[row, :] = u[row, :] - _broadcast_to_length(val, lx)
            elif fixed_var == "x":
                if abs(fixed_val - xmin) <= abs(fixed_val - xmax):
                    col = 0
                    xx = xmin
                else:
                    col = -1
                    xx = xmax
                val = _safe_eval(expr, x=xx, y=y, params=params)
                residual[:, col] = u[:, col] - _broadcast_to_length(val, ly)

    def _source_on_grid(X, Y):
        source_terms = pde_spec.get("source_terms", {}) or {}
        if not source_terms:
            return np.zeros_like(X, dtype=float)
        params = pde_spec.get("parameters", {}) or {}
        expr = None
        if isinstance(source_terms, dict):
            for _, v in source_terms.items():
                expr = v
                break
        else:
            expr = source_terms
        val = _safe_eval(expr, x=X, y=Y, params=params)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return np.full_like(X, float(arr), dtype=float)
        return np.broadcast_to(arr, X.shape).astype(float).copy()

    xmin, xmax = _domain_bounds(pde_spec, "x")
    ymin, ymax = _domain_bounds(pde_spec, "y")

    nx, ny = _find_grid_size(plan, default_n=129)
    x = np.linspace(xmin, xmax, nx)
    y = np.linspace(ymin, ymax, ny)
    hx = (xmax - xmin) / (nx - 1)
    hy = (ymax - ymin) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="xy")
    u = np.zeros((ny, nx), dtype=float)
    _apply_dirichlet_boundaries(u, x, y)

    nxi = nx - 2
    nyi = ny - 2

    if nxi > 0 and nyi > 0:
        main_x = (-2.0 / hx**2) * np.ones(nxi)
        off_x = (1.0 / hx**2) * np.ones(max(nxi - 1, 0))
        Tx = np.diag(main_x)
        if nxi > 1:
            Tx += np.diag(off_x, 1) + np.diag(off_x, -1)

        main_y = (-2.0 / hy**2) * np.ones(nyi)
        off_y = (1.0 / hy**2) * np.ones(max(nyi - 1, 0))
        Ty = np.diag(main_y)
        if nyi > 1:
            Ty += np.diag(off_y, 1) + np.diag(off_y, -1)

        B = np.zeros((nyi, nxi), dtype=float)
        B[0, :] += u[0, 1:-1] / hy**2
        B[-1, :] += u[-1, 1:-1] / hy**2
        B[:, 0] += u[1:-1, 0] / hx**2
        B[:, -1] += u[1:-1, -1] / hx**2

        source = _source_on_grid(X[1:-1, 1:-1], Y[1:-1, 1:-1])
        rhs = source - B

        lam_y, Qy = np.linalg.eigh(Ty)
        lam_x, Qx = np.linalg.eigh(Tx)
        transformed_rhs = Qy.T @ rhs @ Qx
        denom = lam_y[:, None] + lam_x[None, :]
        interior = Qy @ (transformed_rhs / denom) @ Qx.T
        u[1:-1, 1:-1] = interior

    residual = np.zeros_like(u)
    full_source = _source_on_grid(X, Y)
    if nx > 2 and ny > 2:
        residual[1:-1, 1:-1] = (
            (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) / hx**2
            + (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / hy**2
            - full_source[1:-1, 1:-1]
        )

    _boundary_residuals(residual, u, x, y)

    return {
        "u": u,
        "coords": {
            "x": X,
            "y": Y,
        },
        "residual": residual,
    }
