import numpy as np


def solve_pde(pde_spec, plan):
    def _get_bounds(spec, name, default):
        dom = spec.get("domain", {}) if isinstance(spec, dict) else {}
        bounds = dom.get("bounds", {}) if isinstance(dom, dict) else {}
        if name in bounds and len(bounds[name]) == 2:
            return float(bounds[name][0]), float(bounds[name][1])
        a = dom.get(name + "_min", default[0])
        b = dom.get(name + "_max", default[1])
        return float(a), float(b)

    def _plan_int(plan_obj, keys, default):
        if not isinstance(plan_obj, dict):
            return default
        for k in keys:
            if k in plan_obj:
                try:
                    return int(plan_obj[k])
                except Exception:
                    pass
        for container_key in ("grid", "spatial_grid", "resolution", "spatial_resolution"):
            obj = plan_obj.get(container_key)
            if isinstance(obj, dict):
                for k in keys:
                    if k in obj:
                        try:
                            return int(obj[k])
                        except Exception:
                            pass
        return default

    def _sine_basis(n):
        i = np.arange(1, n + 1, dtype=float)[:, None]
        k = np.arange(1, n + 1, dtype=float)[None, :]
        return np.sqrt(2.0 / (n + 1.0)) * np.sin(np.pi * i * k / (n + 1.0))

    def _source_expression(spec):
        if not isinstance(spec, dict):
            return 0.0
        for block_name in ("source_terms", "forcing"):
            block = spec.get(block_name)
            if isinstance(block, dict):
                for key in ("g", "g_expression", "source", "source_expression", "f", "rhs"):
                    if key in block:
                        return block[key]
        for key in ("g", "g_expression", "source", "source_expression", "f", "rhs"):
            if key in spec:
                return spec[key]
        return 0.0

    def _evaluate_source(expr, X, Y):
        if callable(expr):
            val = expr(X, Y)
        elif isinstance(expr, str):
            safe_globals = {"__builtins__": {}, "np": np}
            safe_locals = {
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
            val = eval(expr.replace("^", "**"), safe_globals, safe_locals)
        else:
            val = expr
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            arr = np.full_like(X, float(arr), dtype=float)
        else:
            arr = np.broadcast_to(arr, X.shape).astype(float, copy=False)
        return arr

    def _apply_neg_laplacian_dirichlet(A, hx, hy):
        B = np.zeros_like(A, dtype=float)
        B[1:-1, 1:-1] = (
            (2.0 / hx**2 + 2.0 / hy**2) * A[1:-1, 1:-1]
            - (A[2:, 1:-1] + A[:-2, 1:-1]) / hx**2
            - (A[1:-1, 2:] + A[1:-1, :-2]) / hy**2
        )
        return B

    x0, x1 = _get_bounds(pde_spec, "x", (0.0, 1.0))
    y0, y1 = _get_bounds(pde_spec, "y", (0.0, 1.0))

    nx = _plan_int(plan, ("nx", "n_x", "Nx", "N_x"), None)
    ny = _plan_int(plan, ("ny", "n_y", "Ny", "N_y"), None)
    n_common = _plan_int(plan, ("n", "N", "interior_points"), 63)
    if nx is None:
        nx = n_common
    if ny is None:
        ny = n_common
    nx = max(3, int(nx))
    ny = max(3, int(ny))

    x = np.linspace(x0, x1, nx + 2)
    y = np.linspace(y0, y1, ny + 2)
    hx = (x1 - x0) / (nx + 1)
    hy = (y1 - y0) / (ny + 1)

    X, Y = np.meshgrid(x, y, indexing="ij")
    G = _evaluate_source(_source_expression(pde_spec), X, Y)
    Gint = G[1:-1, 1:-1]

    Sx = _sine_basis(nx)
    Sy = _sine_basis(ny)

    kx = np.arange(1, nx + 1, dtype=float)
    ky = np.arange(1, ny + 1, dtype=float)
    lam_x = 4.0 * np.sin(0.5 * np.pi * kx / (nx + 1.0)) ** 2 / hx**2
    lam_y = 4.0 * np.sin(0.5 * np.pi * ky / (ny + 1.0)) ** 2 / hy**2
    denom = (lam_x[:, None] + lam_y[None, :]) ** 2

    Ghat = Sx.T @ Gint @ Sy
    Uhat = Ghat / denom
    Uint = Sx @ Uhat @ Sy.T

    u = np.zeros((nx + 2, ny + 2), dtype=float)
    u[1:-1, 1:-1] = Uint

    Lu = _apply_neg_laplacian_dirichlet(u, hx, hy)
    L2u = _apply_neg_laplacian_dirichlet(Lu, hx, hy)
    residual = L2u - G

    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]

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
