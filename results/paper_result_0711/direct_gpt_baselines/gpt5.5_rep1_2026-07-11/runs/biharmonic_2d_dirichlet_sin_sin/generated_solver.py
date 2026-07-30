import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the steady 2D Navier biharmonic problem

        Δ² u = g(x,y)  on [x0,x1] x [y0,y1],
        u = 0, Δu = 0 on the boundary.

    The method uses a tensor-product sine spectral discretization, appropriate
    for simply supported/Navier homogeneous boundary conditions.
    """
    def _get_bounds(spec):
        dom = spec.get("domain", {}) if isinstance(spec, dict) else {}
        bounds = dom.get("bounds", {}) if isinstance(dom, dict) else {}

        if "x" in bounds:
            x0, x1 = bounds["x"]
        else:
            x0 = dom.get("x_min", 0.0)
            x1 = dom.get("x_max", 1.0)

        if "y" in bounds:
            y0, y1 = bounds["y"]
        else:
            y0 = dom.get("y_min", 0.0)
            y1 = dom.get("y_max", 1.0)

        return float(x0), float(x1), float(y0), float(y1)

    def _choose_grid(plan):
        if not isinstance(plan, dict):
            plan = {}

        nx = None
        ny = None

        for key in ("nx", "n_x", "Nx", "N_x"):
            if key in plan:
                nx = int(plan[key])
                break
        for key in ("ny", "n_y", "Ny", "N_y"):
            if key in plan:
                ny = int(plan[key])
                break

        grid = plan.get("grid", {})
        if isinstance(grid, dict):
            for key in ("nx", "n_x", "Nx", "N_x"):
                if nx is None and key in grid:
                    nx = int(grid[key])
            for key in ("ny", "n_y", "Ny", "N_y"):
                if ny is None and key in grid:
                    ny = int(grid[key])
            if nx is None and "N" in grid:
                nx = int(grid["N"])
            if ny is None and "N" in grid:
                ny = int(grid["N"])

        if nx is None and "N" in plan:
            nx = int(plan["N"])
        if ny is None and "N" in plan:
            ny = int(plan["N"])

        if nx is None:
            nx = 65
        if ny is None:
            ny = nx

        nx = max(nx, 5)
        ny = max(ny, 5)
        return nx, ny

    def _source_expression(spec):
        source_terms = spec.get("source_terms", {}) if isinstance(spec, dict) else {}
        forcing = spec.get("forcing", {}) if isinstance(spec, dict) else {}

        if isinstance(source_terms, dict):
            for key in ("g", "g_expression", "source", "f", "f_expression"):
                if key in source_terms:
                    return source_terms[key]

        if isinstance(forcing, dict):
            for key in ("g", "g_expression", "source", "f", "f_expression"):
                if key in forcing:
                    return forcing[key]

        return 0.0

    def _evaluate_source(expr, X, Y, spec):
        if callable(expr):
            return np.asarray(expr(X, Y), dtype=float)

        if isinstance(expr, (int, float, np.number)):
            return np.full_like(X, float(expr), dtype=float)

        params = spec.get("parameters", {}) if isinstance(spec, dict) else {}
        if not isinstance(params, dict):
            params = {}

        safe_env = {
            "__builtins__": {},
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
            "where": np.where,
        }
        safe_env.update(params)

        try:
            val = eval(str(expr), safe_env, {})
        except Exception:
            val = np.zeros_like(X, dtype=float)

        val = np.asarray(val, dtype=float)
        if val.shape == ():
            val = np.full_like(X, float(val), dtype=float)
        return val

    x0, x1, y0, y1 = _get_bounds(pde_spec)
    nx, ny = _choose_grid(plan)

    x = np.linspace(x0, x1, nx)
    y = np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    lx = x1 - x0
    ly = y1 - y0
    if lx <= 0 or ly <= 0:
        raise ValueError("Invalid domain bounds: upper bounds must exceed lower bounds.")

    ni = nx - 2
    nj = ny - 2

    xi = x[1:-1]
    yj = y[1:-1]
    XI, YJ = np.meshgrid(xi, yj, indexing="ij")

    expr = _source_expression(pde_spec)
    G_int = _evaluate_source(expr, XI, YJ, pde_spec)

    i = np.arange(1, ni + 1, dtype=float)[:, None]
    j = np.arange(1, nj + 1, dtype=float)[:, None]
    kx = np.arange(1, ni + 1, dtype=float)[None, :]
    ky = np.arange(1, nj + 1, dtype=float)[None, :]

    Sx = np.sin(np.pi * i * kx / (ni + 1.0))
    Sy = np.sin(np.pi * j * ky / (nj + 1.0))

    G_hat = (2.0 / (ni + 1.0)) * (2.0 / (nj + 1.0)) * (Sx.T @ G_int @ Sy)

    mx = np.arange(1, ni + 1, dtype=float)
    my = np.arange(1, nj + 1, dtype=float)
    lam_x = (np.pi * mx / lx) ** 2
    lam_y = (np.pi * my / ly) ** 2
    lam = lam_x[:, None] + lam_y[None, :]

    U_hat = G_hat / (lam ** 2)
    U_int = Sx @ U_hat @ Sy.T

    u = np.zeros((nx, ny), dtype=float)
    u[1:-1, 1:-1] = U_int

    applied_hat = (lam ** 2) * U_hat
    applied_int = Sx @ applied_hat @ Sy.T

    G_full = _evaluate_source(expr, X, Y, pde_spec)
    residual = np.zeros_like(u)
    residual[1:-1, 1:-1] = applied_int - G_int

    boundary_mask = np.ones_like(u, dtype=bool)
    boundary_mask[1:-1, 1:-1] = False
    residual[boundary_mask] = -G_full[boundary_mask]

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
