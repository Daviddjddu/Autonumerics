import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference solver for the provided 2D Poisson problem

        -(u_xx + u_yy) = f(x,y)

    with Dirichlet boundary conditions on a rectangular domain.

    Returns
    -------
    dict with:
        u        : ndarray, shape (nx, ny)
        coords   : dict containing x, y, X, Y arrays
        residual : ndarray, same shape as u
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

    def _choose_grid(plan_obj):
        nx = None
        ny = None

        if isinstance(plan_obj, dict):
            for key in ("nx", "n_x", "num_x", "grid_x"):
                if key in plan_obj:
                    nx = int(plan_obj[key])
                    break
            for key in ("ny", "n_y", "num_y", "grid_y"):
                if key in plan_obj:
                    ny = int(plan_obj[key])
                    break

            grid = plan_obj.get("grid", None)
            if isinstance(grid, dict):
                for key in ("nx", "n_x", "num_x", "grid_x"):
                    if nx is None and key in grid:
                        nx = int(grid[key])
                        break
                for key in ("ny", "n_y", "num_y", "grid_y"):
                    if ny is None and key in grid:
                        ny = int(grid[key])
                        break

        if nx is None:
            nx = 81
        if ny is None:
            ny = 81

        nx = max(nx, 5)
        ny = max(ny, 5)
        return nx, ny

    def _eval_expression(expr, x, y):
        namespace = {
            "np": np,
            "x": x,
            "y": y,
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
        return eval(expr, {"__builtins__": {}}, namespace)

    def _source_function(spec, x, y):
        source_terms = spec.get("source_terms", {}) or {}

        expr = None
        for key in ("f(x,y)", "f", "source", "forcing", "rhs"):
            if key in source_terms:
                expr = source_terms[key]
                break

        if expr is None and len(source_terms) > 0:
            expr = next(iter(source_terms.values()))

        if expr is None:
            return np.zeros_like(x, dtype=float)

        if isinstance(expr, (int, float)):
            return np.full_like(x, float(expr), dtype=float)

        if callable(expr):
            return np.asarray(expr(x, y), dtype=float)

        return np.asarray(_eval_expression(str(expr), x, y), dtype=float)

    def _dirichlet_value(spec, x, y):
        bcs = spec.get("boundary_conditions", {}) or {}
        values = bcs.get("values", {}) or {}

        val = None
        if isinstance(values, dict):
            for key in (
                "u(x, y) on boundary",
                "u on boundary",
                "boundary",
                "Dirichlet",
                "u",
            ):
                if key in values:
                    val = values[key]
                    break
            if val is None and len(values) > 0:
                val = next(iter(values.values()))
        else:
            val = values

        if val is None:
            val = 0.0

        if isinstance(val, (int, float)):
            return np.full_like(x, float(val), dtype=float)

        if callable(val):
            return np.asarray(val(x, y), dtype=float)

        return np.asarray(_eval_expression(str(val), x, y), dtype=float)

    x_min, x_max, y_min, y_max = _get_domain_bounds(pde_spec)
    nx, ny = _choose_grid(plan)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    hx = (x_max - x_min) / (nx - 1)
    hy = (y_max - y_min) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    u = np.zeros((nx, ny), dtype=float)

    # Dirichlet boundary data.
    u[0, :] = _dirichlet_value(pde_spec, X[0, :], Y[0, :])
    u[-1, :] = _dirichlet_value(pde_spec, X[-1, :], Y[-1, :])
    u[:, 0] = _dirichlet_value(pde_spec, X[:, 0], Y[:, 0])
    u[:, -1] = _dirichlet_value(pde_spec, X[:, -1], Y[:, -1])

    nxi = nx - 2
    nyi = ny - 2

    xi = x[1:-1]
    yi = y[1:-1]
    XI, YI = np.meshgrid(xi, yi, indexing="ij")

    f_int = _source_function(pde_spec, XI, YI)

    # Incorporate nonzero Dirichlet data into the interior RHS.
    rhs = np.array(f_int, dtype=float, copy=True)
    rhs[0, :] += u[0, 1:-1] / hx**2
    rhs[-1, :] += u[-1, 1:-1] / hx**2
    rhs[:, 0] += u[1:-1, 0] / hy**2
    rhs[:, -1] += u[1:-1, -1] / hy**2

    # 1D finite-difference positive Laplacian matrices:
    # T approximates -d^2/dx^2 with Dirichlet boundaries.
    Tx = np.zeros((nxi, nxi), dtype=float)
    Ty = np.zeros((nyi, nyi), dtype=float)

    diag_x = 2.0 / hx**2
    off_x = -1.0 / hx**2
    diag_y = 2.0 / hy**2
    off_y = -1.0 / hy**2

    np.fill_diagonal(Tx, diag_x)
    if nxi > 1:
        idx = np.arange(nxi - 1)
        Tx[idx, idx + 1] = off_x
        Tx[idx + 1, idx] = off_x

    np.fill_diagonal(Ty, diag_y)
    if nyi > 1:
        idy = np.arange(nyi - 1)
        Ty[idy, idy + 1] = off_y
        Ty[idy + 1, idy] = off_y

    # Direct separable eigensolve:
    # (Tx U + U Ty) = rhs.
    lam_x, Qx = np.linalg.eigh(Tx)
    lam_y, Qy = np.linalg.eigh(Ty)

    rhs_hat = Qx.T @ rhs @ Qy
    denom = lam_x[:, None] + lam_y[None, :]
    u_hat = rhs_hat / denom
    u_int = Qx @ u_hat @ Qy.T

    u[1:-1, 1:-1] = u_int

    # Pointwise residual.
    # Interior: discrete PDE residual, -(u_xx + u_yy) - f.
    # Boundary: Dirichlet residual, u - g.
    residual = np.zeros_like(u)

    f_all = _source_function(pde_spec, X, Y)

    lap_int = (
        (u[:-2, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[2:, 1:-1]) / hx**2
        + (u[1:-1, :-2] - 2.0 * u[1:-1, 1:-1] + u[1:-1, 2:]) / hy**2
    )
    residual[1:-1, 1:-1] = -lap_int - f_all[1:-1, 1:-1]

    g_left = _dirichlet_value(pde_spec, X[0, :], Y[0, :])
    g_right = _dirichlet_value(pde_spec, X[-1, :], Y[-1, :])
    g_bottom = _dirichlet_value(pde_spec, X[:, 0], Y[:, 0])
    g_top = _dirichlet_value(pde_spec, X[:, -1], Y[:, -1])

    residual[0, :] = u[0, :] - g_left
    residual[-1, :] = u[-1, :] - g_right
    residual[:, 0] = u[:, 0] - g_bottom
    residual[:, -1] = u[:, -1] - g_top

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
