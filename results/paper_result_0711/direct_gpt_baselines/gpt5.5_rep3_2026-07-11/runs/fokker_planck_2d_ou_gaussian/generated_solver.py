import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    lam = float(params.get("lambda", params.get("lam", 1.0)))
    Lpar = float(params.get("L", 6.0))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -Lpar), domain.get("x_max", Lpar)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", -Lpar), domain.get("y_max", Lpar)])
    x_min, x_max = float(x_min), float(x_max)
    y_min, y_max = float(y_min), float(y_max)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    grid_plan = {}
    if isinstance(plan, dict):
        grid_plan = plan.get("grid", {}) or {}

    target_dx = float(grid_plan.get("dx", 0.1))
    nx = int(grid_plan.get("nx", round((x_max - x_min) / target_dx) + 1))
    ny = int(grid_plan.get("ny", round((y_max - y_min) / target_dx) + 1))
    nx = max(nx, 41)
    ny = max(ny, 41)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    T = tf - t0
    if T < 0:
        raise ValueError("final time must be greater than or equal to initial time")

    requested_dt = grid_plan.get("dt", None)
    if requested_dt is None:
        requested_dt = 0.005
    requested_dt = float(requested_dt)

    if T == 0.0:
        nt = 0
        dt = 0.0
        t = np.array([t0], dtype=float)
    else:
        nt = max(1, int(np.ceil(T / requested_dt)))
        dt = T / nt
        t = np.linspace(t0, tf, nt + 1)

    X, Y = np.meshgrid(x, y, indexing="xy")

    ic_expr = pde_spec.get("initial_condition", "")
    if isinstance(ic_expr, str) and ic_expr.strip():
        safe_locals = {
            "np": np,
            "x": X,
            "y": Y,
            "X": X,
            "Y": Y,
            "D": D,
            "lam": lam,
            "lambda_": lam,
            "L": Lpar,
            "t": t0,
        }
        u0 = np.array(eval(ic_expr, {"__builtins__": {}}, safe_locals), dtype=float)
        if u0.shape == ():
            u0 = np.full((ny, nx), float(u0), dtype=float)
    else:
        u0 = (1.0 / (2.0 * np.pi)) * np.exp(-0.5 * (X * X + Y * Y))

    u0 = np.array(u0, dtype=float, copy=True)
    if u0.shape != (ny, nx):
        u0 = np.broadcast_to(u0, (ny, nx)).astype(float, copy=True)

    def enforce_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    enforce_bc(u0)

    mx = nx - 2
    my = ny - 2

    xi = x[1:-1]
    xim = x[:-2]
    xip = x[2:]
    yi = y[1:-1]
    yim = y[:-2]
    yip = y[2:]

    lower_x = D / dx**2 - lam * xim / (2.0 * dx)
    diag_x = -2.0 * D / dx**2 * np.ones_like(xi)
    upper_x = D / dx**2 + lam * xip / (2.0 * dx)

    lower_y = D / dy**2 - lam * yim / (2.0 * dy)
    diag_y = -2.0 * D / dy**2 * np.ones_like(yi)
    upper_y = D / dy**2 + lam * yip / (2.0 * dy)

    def apply_Lx(U):
        V = np.zeros_like(U)
        V[:, 1:-1] = (
            lower_x[None, :] * U[:, :-2]
            + diag_x[None, :] * U[:, 1:-1]
            + upper_x[None, :] * U[:, 2:]
        )
        V[:, 0] = 0.0
        V[:, -1] = 0.0
        return V

    def apply_Ly(U):
        V = np.zeros_like(U)
        V[1:-1, :] = (
            lower_y[:, None] * U[:-2, :]
            + diag_y[:, None] * U[1:-1, :]
            + upper_y[:, None] * U[2:, :]
        )
        V[0, :] = 0.0
        V[-1, :] = 0.0
        return V

    def tridiagonal_solve_batch(a_sub, b_diag, c_sup, rhs):
        nlines, n = rhs.shape
        if n == 0:
            return rhs.copy()
        out = np.empty_like(rhs, dtype=float)
        cp = np.empty(max(n - 1, 0), dtype=float)
        dp = np.empty((nlines, n), dtype=float)

        denom = b_diag[0]
        if n > 1:
            cp[0] = c_sup[0] / denom
        dp[:, 0] = rhs[:, 0] / denom

        for k in range(1, n):
            denom = b_diag[k] - a_sub[k - 1] * cp[k - 1]
            if k < n - 1:
                cp[k] = c_sup[k] / denom
            dp[:, k] = (rhs[:, k] - a_sub[k - 1] * dp[:, k - 1]) / denom

        out[:, -1] = dp[:, -1]
        for k in range(n - 2, -1, -1):
            out[:, k] = dp[:, k] - cp[k] * out[:, k + 1]
        return out

    a = 0.5 * dt

    if nt > 0:
        main_x = 1.0 - a * diag_x
        sub_x = -a * lower_x[1:]
        sup_x = -a * upper_x[:-1]

        main_y = 1.0 - a * diag_y
        sub_y = -a * lower_y[1:]
        sup_y = -a * upper_y[:-1]
    else:
        main_x = sub_x = sup_x = main_y = sub_y = sup_y = None

    def solve_implicit_x(R):
        Z = np.array(R, dtype=float, copy=True)
        rhs = Z[:, 1:-1]
        sol = tridiagonal_solve_batch(sub_x, main_x, sup_x, rhs)
        Z[:, 1:-1] = sol
        enforce_bc(Z)
        return Z

    def solve_implicit_y(R):
        Z = np.array(R, dtype=float, copy=True)
        rhs = Z[1:-1, :].T
        sol = tridiagonal_solve_batch(sub_y, main_y, sup_y, rhs)
        Z[1:-1, :] = sol.T
        enforce_bc(Z)
        return Z

    Uhist = np.empty((nt + 1, ny, nx), dtype=float)
    Uhist[0] = u0

    U = u0.copy()
    for n in range(nt):
        W = U + a * apply_Ly(U)
        enforce_bc(W)
        R = W + a * apply_Lx(W)
        enforce_bc(R)
        Z = solve_implicit_y(R)
        U = solve_implicit_x(Z)
        U[U < -1e-14] = 0.0
        enforce_bc(U)
        Uhist[n + 1] = U

    residual = np.zeros_like(Uhist)
    if nt == 0:
        residual[0] = -apply_Lx(Uhist[0]) - apply_Ly(Uhist[0])
    else:
        for k in range(nt + 1):
            if k == 0:
                dudt = (Uhist[1] - Uhist[0]) / dt
            elif k == nt:
                dudt = (Uhist[nt] - Uhist[nt - 1]) / dt
            else:
                dudt = (Uhist[k + 1] - Uhist[k - 1]) / (2.0 * dt)
            residual[k] = dudt - apply_Lx(Uhist[k]) - apply_Ly(Uhist[k])
            residual[k, 0, :] = 0.0
            residual[k, -1, :] = 0.0
            residual[k, :, 0] = 0.0
            residual[k, :, -1] = 0.0

    coords = {"x": x, "y": y, "t": t}
    return {"u": Uhist, "coords": coords, "t": t, "residual": residual}
