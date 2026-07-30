import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference solver for the supplied 2D Helmholtz problem

        -(u_xx + u_yy) + k^2 u = f(x,y)

    with Dirichlet boundary conditions on a rectangular domain.

    Returns
    -------
    dict with keys:
        'u'        : ndarray, solution on the full grid, shape (nx, ny)
        'coords'   : dict of coordinate arrays
        'residual' : ndarray, pointwise discrete PDE/BC residual, shape (nx, ny)
    """

    def _get_domain_bounds(spec):
        dom = spec.get("domain", {})
        bounds = dom.get("bounds", {})

        if "x" in bounds:
            x_min, x_max = bounds["x"]
        else:
            x_min = dom.get("x_min", 0.0)
            x_max = dom.get("x_max", 1.0)

        if "y" in bounds:
            y_min, y_max = bounds["y"]
        else:
            y_min = dom.get("y_min", 0.0)
            y_max = dom.get("y_max", 1.0)

        return float(x_min), float(x_max), float(y_min), float(y_max)

    def _safe_eval(expr, local_dict):
        if expr is None:
            return None
        if isinstance(expr, (int, float, np.number)):
            return expr
        if callable(expr):
            return expr
        if isinstance(expr, str):
            safe_globals = {
                "__builtins__": {},
                "np": np,
                "sin": np.sin,
                "cos": np.cos,
                "tan": np.tan,
                "exp": np.exp,
                "sqrt": np.sqrt,
                "log": np.log,
                "pi": np.pi,
                "abs": np.abs,
                "minimum": np.minimum,
                "maximum": np.maximum,
            }
            safe_globals.update(local_dict)
            return eval(expr, safe_globals, {})
        return expr

    def _as_array_value(value, Xb, Yb, params):
        local = {"x": Xb, "y": Yb, "X": Xb, "Y": Yb}
        local.update(params)

        if value is None:
            return np.zeros_like(Xb, dtype=float)

        if callable(value):
            out = value(Xb, Yb)
        else:
            out = _safe_eval(value, local)

        if np.isscalar(out):
            return np.full_like(Xb, float(out), dtype=float)

        return np.asarray(out, dtype=float)

    def _extract_source_expression(spec):
        source_terms = spec.get("source_terms", {}) or {}
        forcing = spec.get("forcing", {}) or {}

        candidates = [
            source_terms.get("f_expression"),
            source_terms.get("f(x, y)"),
            source_terms.get("f"),
            forcing.get("f_expression"),
            forcing.get("f(x, y)"),
            forcing.get("f"),
        ]

        for c in candidates:
            if c is not None:
                return c
        return None

    def _choose_grid(spec, plan):
        grid = {}
        if isinstance(plan, dict):
            grid.update(plan.get("grid", {}) or {})
            grid.update(plan.get("discretization", {}) or {})

        nx = grid.get("nx", grid.get("N_x", grid.get("num_x", None)))
        ny = grid.get("ny", grid.get("N_y", grid.get("num_y", None)))

        if nx is None:
            nx = grid.get("N", None)
        if ny is None:
            ny = grid.get("N", None)

        if nx is None:
            nx = spec.get("nx", spec.get("N_x", None))
        if ny is None:
            ny = spec.get("ny", spec.get("N_y", None))

        if nx is None:
            nx = 129
        if ny is None:
            ny = 129

        nx = int(nx)
        ny = int(ny)

        nx = max(nx, 3)
        ny = max(ny, 3)

        return nx, ny

    def _sine_basis(n):
        idx = np.arange(1, n + 1, dtype=float)
        return np.sqrt(2.0 / (n + 1.0)) * np.sin(
            np.pi * np.outer(idx, idx) / (n + 1.0)
        )

    params = dict(pde_spec.get("parameters", {}) or {})
    k = float(params.get("k", 0.0))

    x_min, x_max, y_min, y_max = _get_domain_bounds(pde_spec)
    nx, ny = _choose_grid(pde_spec, plan)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    hx = (x_max - x_min) / (nx - 1)
    hy = (y_max - y_min) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    local_eval = {
        "x": X,
        "y": Y,
        "X": X,
        "Y": Y,
        "np": np,
    }
    local_eval.update(params)

    f_expr = _extract_source_expression(pde_spec)
    if f_expr is None:
        F = np.zeros((nx, ny), dtype=float)
    else:
        F_eval = _safe_eval(f_expr, local_eval)
        if np.isscalar(F_eval):
            F = np.full((nx, ny), float(F_eval), dtype=float)
        else:
            F = np.asarray(F_eval, dtype=float)
            if F.shape != (nx, ny):
                F = np.broadcast_to(F, (nx, ny)).astype(float).copy()

    bc = pde_spec.get("boundary_conditions", {}) or {}
    bc_values = bc.get("values", {}) or {}

    u = np.zeros((nx, ny), dtype=float)

    default_bc = bc_values.get("u", 0.0)

    left_bc = bc_values.get("left", bc_values.get("x_min", default_bc))
    right_bc = bc_values.get("right", bc_values.get("x_max", default_bc))
    bottom_bc = bc_values.get("bottom", bc_values.get("y_min", default_bc))
    top_bc = bc_values.get("top", bc_values.get("y_max", default_bc))

    u[0, :] = _as_array_value(left_bc, X[0, :], Y[0, :], params)
    u[-1, :] = _as_array_value(right_bc, X[-1, :], Y[-1, :], params)
    u[:, 0] = _as_array_value(bottom_bc, X[:, 0], Y[:, 0], params)
    u[:, -1] = _as_array_value(top_bc, X[:, -1], Y[:, -1], params)

    nxi = nx - 2
    nyi = ny - 2

    rhs = F[1:-1, 1:-1].copy()

    rhs[0, :] += u[0, 1:-1] / hx**2
    rhs[-1, :] += u[-1, 1:-1] / hx**2
    rhs[:, 0] += u[1:-1, 0] / hy**2
    rhs[:, -1] += u[1:-1, -1] / hy**2

    Sx = _sine_basis(nxi)
    Sy = _sine_basis(nyi)

    px = np.arange(1, nxi + 1, dtype=float)
    py = np.arange(1, nyi + 1, dtype=float)

    lam_x = 4.0 * np.sin(0.5 * np.pi * px / (nxi + 1.0))**2 / hx**2
    lam_y = 4.0 * np.sin(0.5 * np.pi * py / (nyi + 1.0))**2 / hy**2

    denom = lam_x[:, None] + lam_y[None, :] + k**2

    rhs_hat = Sx.T @ rhs @ Sy
    u_hat = rhs_hat / denom
    u[1:-1, 1:-1] = Sx @ u_hat @ Sy.T

    residual = np.zeros_like(u)

    residual[1:-1, 1:-1] = (
        (2.0 * u[1:-1, 1:-1] - u[:-2, 1:-1] - u[2:, 1:-1]) / hx**2
        + (2.0 * u[1:-1, 1:-1] - u[1:-1, :-2] - u[1:-1, 2:]) / hy**2
        + k**2 * u[1:-1, 1:-1]
        - F[1:-1, 1:-1]
    )

    residual[0, :] = u[0, :] - _as_array_value(left_bc, X[0, :], Y[0, :], params)
    residual[-1, :] = u[-1, :] - _as_array_value(right_bc, X[-1, :], Y[-1, :], params)
    residual[:, 0] = u[:, 0] - _as_array_value(bottom_bc, X[:, 0], Y[:, 0], params)
    residual[:, -1] = u[:, -1] - _as_array_value(top_bc, X[:, -1], Y[:, -1], params)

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
