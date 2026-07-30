import numpy as np

def solve_pde(pde_spec, plan):
    def _get_bounds(spec, name, default):
        dom = spec.get("domain", {}) or {}
        bounds = dom.get("bounds", {}) or {}
        if name in bounds and bounds[name] is not None:
            return float(bounds[name][0]), float(bounds[name][1])
        lo = dom.get(name + "_min", default[0])
        hi = dom.get(name + "_max", default[1])
        return float(lo), float(hi)

    def _plan_int(keys, default):
        if not isinstance(plan, dict):
            return default
        for k in keys:
            if k in plan:
                try:
                    return int(plan[k])
                except Exception:
                    pass
        grid = plan.get("grid", {}) if isinstance(plan.get("grid", {}), dict) else {}
        for k in keys:
            if k in grid:
                try:
                    return int(grid[k])
                except Exception:
                    pass
        return default

    def _eval_expr(expr, xval, yval):
        if expr is None:
            return np.zeros(np.broadcast(np.asarray(xval), np.asarray(yval)).shape, dtype=float)
        if isinstance(expr, (int, float, np.number)):
            out_shape = np.broadcast(np.asarray(xval), np.asarray(yval)).shape
            return np.full(out_shape, float(expr), dtype=float)

        expr = str(expr).strip()
        safe_globals = {"__builtins__": {}}
        safe_locals = {
            "np": np,
            "x": xval,
            "y": yval,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "sinh": np.sinh,
            "cosh": np.cosh,
            "tanh": np.tanh,
            "exp": np.exp,
            "log": np.log,
            "sqrt": np.sqrt,
            "abs": np.abs,
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        val = eval(expr, safe_globals, safe_locals)
        val = np.asarray(val, dtype=float)
        out_shape = np.broadcast(np.asarray(xval), np.asarray(yval)).shape
        if val.shape == ():
            val = np.full(out_shape, float(val), dtype=float)
        else:
            val = np.broadcast_to(val, out_shape).astype(float, copy=False)
        return val

    def _find_bc_expr(values, side):
        if not isinstance(values, dict):
            return None
        candidates = {
            "bottom": ["u(x,0)", "u(x,y_min)", "u(x, ymin)", "bottom", "y=0", "y_min"],
            "top": ["u(x,1)", "u(x,y_max)", "u(x, ymax)", "top", "y=1", "y_max"],
            "left": ["u(0,y)", "u(x_min,y)", "u(xmin,y)", "left", "x=0", "x_min"],
            "right": ["u(1,y)", "u(x_max,y)", "u(xmax,y)", "right", "x=1", "x_max"],
        }
        compact = {}
        for k, v in values.items():
            compact[str(k).replace(" ", "").lower()] = v
        for key in candidates[side]:
            ck = key.replace(" ", "").lower()
            if ck in compact:
                return compact[ck]

        for k, v in values.items():
            kk = str(k).replace(" ", "").lower()
            if side == "bottom" and (",0)" in kk or "y=0" in kk or "bottom" in kk):
                return v
            if side == "top" and (",1)" in kk or "y=1" in kk or "top" in kk):
                return v
            if side == "left" and ("(0," in kk or "x=0" in kk or "left" in kk):
                return v
            if side == "right" and ("(1," in kk or "x=1" in kk or "right" in kk):
                return v
        return None

    def _source_on_interior(spec, xi, yi):
        source_terms = spec.get("source_terms", {}) or {}
        if not source_terms:
            return np.zeros((xi.size, yi.size), dtype=float)

        expr = None
        if isinstance(source_terms, dict):
            for key in ("f", "source", "rhs", "forcing", "s"):
                if key in source_terms:
                    expr = source_terms[key]
                    break
            if expr is None and len(source_terms) == 1:
                expr = next(iter(source_terms.values()))
        else:
            expr = source_terms

        if expr is None:
            return np.zeros((xi.size, yi.size), dtype=float)

        X_i, Y_i = np.meshgrid(xi, yi, indexing="ij")
        return _eval_expr(expr, X_i, Y_i)

    x_min, x_max = _get_bounds(pde_spec, "x", (0.0, 1.0))
    y_min, y_max = _get_bounds(pde_spec, "y", (0.0, 1.0))

    nx = max(5, _plan_int(("nx", "n_x", "grid_points_x", "num_x"), 101))
    ny = max(5, _plan_int(("ny", "n_y", "grid_points_y", "num_y"), 101))

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    hx = (x_max - x_min) / (nx - 1)
    hy = (y_max - y_min) / (ny - 1)

    u = np.zeros((nx, ny), dtype=float)

    bc = (pde_spec.get("boundary_conditions", {}) or {}).get("values", {}) or {}
    bottom_expr = _find_bc_expr(bc, "bottom")
    top_expr = _find_bc_expr(bc, "top")
    left_expr = _find_bc_expr(bc, "left")
    right_expr = _find_bc_expr(bc, "right")

    bottom_vals = _eval_expr(bottom_expr if bottom_expr is not None else 0.0, x, np.full_like(x, y_min))
    top_vals = _eval_expr(top_expr if top_expr is not None else 0.0, x, np.full_like(x, y_max))
    left_vals = _eval_expr(left_expr if left_expr is not None else 0.0, np.full_like(y, x_min), y)
    right_vals = _eval_expr(right_expr if right_expr is not None else 0.0, np.full_like(y, x_max), y)

    u[:, 0] = bottom_vals
    u[:, -1] = top_vals
    u[0, :] = left_vals
    u[-1, :] = right_vals

    corner_values = [
        [bottom_vals[0], left_vals[0]],
        [bottom_vals[-1], right_vals[0]],
        [top_vals[0], left_vals[-1]],
        [top_vals[-1], right_vals[-1]],
    ]
    u[0, 0] = np.mean(corner_values[0])
    u[-1, 0] = np.mean(corner_values[1])
    u[0, -1] = np.mean(corner_values[2])
    u[-1, -1] = np.mean(corner_values[3])

    nxi = nx - 2
    nyi = ny - 2

    if nxi > 0 and nyi > 0:
        xi = x[1:-1]
        yi = y[1:-1]

        rhs = _source_on_interior(pde_spec, xi, yi)

        rhs[0, :] -= u[0, 1:-1] / (hx * hx)
        rhs[-1, :] -= u[-1, 1:-1] / (hx * hx)
        rhs[:, 0] -= u[1:-1, 0] / (hy * hy)
        rhs[:, -1] -= u[1:-1, -1] / (hy * hy)

        ix = np.arange(1, nxi + 1, dtype=float)
        jx = np.arange(1, nxi + 1, dtype=float)
        iy = np.arange(1, nyi + 1, dtype=float)
        jy = np.arange(1, nyi + 1, dtype=float)

        sx = np.sqrt(2.0 / (nxi + 1.0)) * np.sin(np.pi * np.outer(ix, jx) / (nxi + 1.0))
        sy = np.sqrt(2.0 / (nyi + 1.0)) * np.sin(np.pi * np.outer(iy, jy) / (nyi + 1.0))

        lam_x = -4.0 * np.sin(np.pi * jx / (2.0 * (nxi + 1.0))) ** 2 / (hx * hx)
        lam_y = -4.0 * np.sin(np.pi * jy / (2.0 * (nyi + 1.0))) ** 2 / (hy * hy)

        rhs_hat = sx.T @ rhs @ sy
        u_hat = rhs_hat / (lam_x[:, None] + lam_y[None, :])
        u[1:-1, 1:-1] = sx @ u_hat @ sy.T

    residual = np.zeros_like(u)

    if nxi > 0 and nyi > 0:
        source_i = _source_on_interior(pde_spec, x[1:-1], y[1:-1])
        residual[1:-1, 1:-1] = (
            (u[:-2, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[2:, 1:-1]) / (hx * hx)
            + (u[1:-1, :-2] - 2.0 * u[1:-1, 1:-1] + u[1:-1, 2:]) / (hy * hy)
            - source_i
        )

    residual[:, 0] = u[:, 0] - bottom_vals
    residual[:, -1] = u[:, -1] - top_vals
    residual[0, :] = u[0, :] - left_vals
    residual[-1, :] = u[-1, :] - right_vals

    residual[0, 0] = u[0, 0] - np.mean([bottom_vals[0], left_vals[0]])
    residual[-1, 0] = u[-1, 0] - np.mean([bottom_vals[-1], right_vals[0]])
    residual[0, -1] = u[0, -1] - np.mean([top_vals[0], left_vals[-1]])
    residual[-1, -1] = u[-1, -1] - np.mean([top_vals[-1], right_vals[-1]])

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
        },
        "residual": residual,
    }
