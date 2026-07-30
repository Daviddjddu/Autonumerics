import numpy as np


def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference solver for the supplied 2D Poisson problem

        -(u_xx + u_yy) = f(x,y)

    on a rectangular domain with Dirichlet boundary conditions.

    Returns
    -------
    dict with keys:
        "u"        : ndarray, shape (nx, ny)
        "coords"   : dict containing 1D arrays "x", "y" and 2D arrays "X", "Y"
        "residual" : ndarray, same shape as u
    """

    if plan is None:
        plan = {}

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})

    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))

    if "y" in bounds:
        y_min, y_max = float(bounds["y"][0]), float(bounds["y"][1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    grid_plan = plan.get("grid", {}) if isinstance(plan, dict) else {}

    nx = int(grid_plan.get("nx", plan.get("nx", 129) if isinstance(plan, dict) else 129))
    ny = int(grid_plan.get("ny", plan.get("ny", 129) if isinstance(plan, dict) else 129))

    nx = max(nx, 3)
    ny = max(ny, 3)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    hx = (x_max - x_min) / (nx - 1)
    hy = (y_max - y_min) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    def _as_array(value):
        arr = np.asarray(value, dtype=float)
        if arr.shape == ():
            return np.full_like(X, float(arr), dtype=float)
        if arr.shape == X.shape:
            return arr.astype(float, copy=False)
        try:
            return np.broadcast_to(arr, X.shape).astype(float, copy=False)
        except Exception:
            return np.full_like(X, float(np.ravel(arr)[0]), dtype=float)

    def _eval_expr(expr):
        if expr is None:
            return np.zeros_like(X)

        if isinstance(expr, (int, float, np.integer, np.floating)):
            return np.full_like(X, float(expr), dtype=float)

        if isinstance(expr, str):
            namespace = {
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
            value = eval(expr, {"__builtins__": {}}, namespace)
            return _as_array(value)

        return _as_array(expr)

    source_terms = pde_spec.get("source_terms", {}) or {}
    f_expr = None
    if isinstance(source_terms, dict) and source_terms:
        for key, value in source_terms.items():
            if "f" in str(key):
                f_expr = value
                break
        if f_expr is None:
            f_expr = next(iter(source_terms.values()))

    f = _eval_expr(f_expr)

    u = np.zeros((nx, ny), dtype=float)

    bc = pde_spec.get("boundary_conditions", {}) or {}
    bc_type = str(bc.get("type", "Dirichlet")).lower()
    bc_values = bc.get("values", {}) or {}

    g_expr = 0.0
    if isinstance(bc_values, dict) and bc_values:
        g_expr = next(iter(bc_values.values()))
    elif bc_values not in ({}, None):
        g_expr = bc_values

    g = _eval_expr(g_expr)

    if "dirichlet" in bc_type:
        u[0, :] = g[0, :]
        u[-1, :] = g[-1, :]
        u[:, 0] = g[:, 0]
        u[:, -1] = g[:, -1]

    mx = nx - 2
    my = ny - 2

    rhs = f[1:-1, 1:-1].copy()

    if "dirichlet" in bc_type:
        rhs[0, :] += u[0, 1:-1] / hx**2
        rhs[-1, :] += u[-1, 1:-1] / hx**2
        rhs[:, 0] += u[1:-1, 0] / hy**2
        rhs[:, -1] += u[1:-1, -1] / hy**2

    ix = np.arange(1, mx + 1, dtype=float)
    iy = np.arange(1, my + 1, dtype=float)

    Sx = np.sqrt(2.0 / (mx + 1.0)) * np.sin(np.pi * np.outer(ix, ix) / (mx + 1.0))
    Sy = np.sqrt(2.0 / (my + 1.0)) * np.sin(np.pi * np.outer(iy, iy) / (my + 1.0))

    lambdax = 4.0 / hx**2 * np.sin(np.pi * ix / (2.0 * (mx + 1.0)))**2
    lambday = 4.0 / hy**2 * np.sin(np.pi * iy / (2.0 * (my + 1.0)))**2

    rhs_hat = Sx @ rhs @ Sy.T
    u_hat = rhs_hat / (lambdax[:, None] + lambday[None, :])
    u_inner = Sx.T @ u_hat @ Sy

    u[1:-1, 1:-1] = u_inner

    residual = np.zeros_like(u)

    lap_inner = (
        (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / hx**2
        + (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) / hy**2
    )

    residual[1:-1, 1:-1] = -lap_inner - f[1:-1, 1:-1]

    if "dirichlet" in bc_type:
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
