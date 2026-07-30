import numpy as np

def solve_pde(pde_spec, plan):
    if pde_spec is None:
        pde_spec = {}
    if plan is None:
        plan = {}

    params = pde_spec.get("parameters", {}) or {}
    D = float(params.get("D", 0.5))
    lam = float(params.get("lambda", params.get("lam", params.get("lambda_", 1.0))))
    L = float(params.get("L", 6.0))

    domain = pde_spec.get("domain", {}) or {}
    bounds = domain.get("bounds", {}) or {}
    x_min = float(bounds.get("x", [domain.get("x_min", -L), domain.get("x_max", L)])[0])
    x_max = float(bounds.get("x", [domain.get("x_min", -L), domain.get("x_max", L)])[1])
    y_min = float(bounds.get("y", [domain.get("y_min", -L), domain.get("y_max", L)])[0])
    y_max = float(bounds.get("y", [domain.get("y_min", -L), domain.get("y_max", L)])[1])

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    grid_plan = plan.get("grid", {}) if isinstance(plan.get("grid", {}), dict) else {}
    nx = int(plan.get("nx", grid_plan.get("nx", 101)))
    ny = int(plan.get("ny", grid_plan.get("ny", 101)))
    nx = max(nx, 9)
    ny = max(ny, 9)

    x = np.linspace(x_min, x_max, nx, dtype=float)
    y = np.linspace(y_min, y_max, ny, dtype=float)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    X, Y = np.meshgrid(x, y, indexing="ij")

    def _eval_expression(expr, Xv, Yv, tv):
        env = {
            "np": np,
            "x": Xv,
            "y": Yv,
            "t": tv,
            "D": D,
            "lam": lam,
            "lambda_": lam,
            "L": L,
            "pi": np.pi,
            "exp": np.exp,
            "sin": np.sin,
            "cos": np.cos,
            "sqrt": np.sqrt,
        }
        return eval(expr, {"__builtins__": {}}, env)

    ic_expr = pde_spec.get("initial_condition", "")
    if isinstance(ic_expr, str) and ic_expr.strip():
        rho0 = np.asarray(_eval_expression(ic_expr, X, Y, t0), dtype=float)
    else:
        rho0 = (1.0 / (2.0 * np.pi)) * np.exp(-(X * X + Y * Y) / 2.0)

    if rho0.shape != (nx, ny):
        rho0 = np.broadcast_to(rho0, (nx, ny)).astype(float).copy()
    else:
        rho0 = rho0.astype(float, copy=True)

    bc = pde_spec.get("boundary_conditions", {}) or {}
    bc_type = str(bc.get("type", "Dirichlet")).lower()
    bc_values = bc.get("values", "")

    def _bc_value(side, xb, yb, tv):
        expr = bc_values
        if isinstance(bc_values, dict):
            expr = bc_values.get(side, bc_values.get("value", bc_values.get("default", "")))

        if expr is None or expr == "":
            return np.zeros(np.broadcast(xb, yb).shape, dtype=float)

        if isinstance(expr, (int, float, np.number)):
            return np.full(np.broadcast(xb, yb).shape, float(expr), dtype=float)

        if isinstance(expr, str):
            val = _eval_expression(expr, np.asarray(xb, dtype=float), np.asarray(yb, dtype=float), tv)
            return np.asarray(val, dtype=float) + np.zeros(np.broadcast(xb, yb).shape, dtype=float)

        return np.zeros(np.broadcast(xb, yb).shape, dtype=float)

    def _apply_boundary(rho, tv):
        if "dirichlet" in bc_type:
            rho[0, :] = _bc_value("x_min", np.full_like(y, x[0]), y, tv)
            rho[-1, :] = _bc_value("x_max", np.full_like(y, x[-1]), y, tv)
            rho[:, 0] = _bc_value("y_min", x, np.full_like(x, y[0]), tv)
            rho[:, -1] = _bc_value("y_max", x, np.full_like(x, y[-1]), tv)
        else:
            rho[0, :] = rho[1, :]
            rho[-1, :] = rho[-2, :]
            rho[:, 0] = rho[:, 1]
            rho[:, -1] = rho[:, -2]

    _apply_boundary(rho0, t0)

    x_faces = 0.5 * (x[:-1] + x[1:])
    y_faces = 0.5 * (y[:-1] + y[1:])
    ax_faces = -lam * x_faces
    ay_faces = -lam * y_faces

    max_ax = float(np.max(np.abs(ax_faces))) if ax_faces.size else 0.0
    max_ay = float(np.max(np.abs(ay_faces))) if ay_faces.size else 0.0
    diffusion_rate = 2.0 * max(D, 0.0) * (1.0 / dx**2 + 1.0 / dy**2)
    advection_rate = max_ax / dx + max_ay / dy
    total_rate = diffusion_rate + advection_rate

    if tf == t0:
        nsteps = 0
        t = np.array([t0], dtype=float)
    else:
        if total_rate > 0.0:
            dt_stable = 0.75 / total_rate
        else:
            dt_stable = abs(tf - t0)
        requested_dt = plan.get("dt", None)
        if requested_dt is not None:
            dt_stable = min(dt_stable, abs(float(requested_dt)))
        nsteps = int(np.ceil(abs(tf - t0) / dt_stable))
        nsteps = max(nsteps, 1)
        t = np.linspace(t0, tf, nsteps + 1, dtype=float)

    def _rhs_finite_volume(rho):
        rhs = np.zeros_like(rho)

        left = rho[:-1, :]
        right = rho[1:, :]
        ax = ax_faces[:, None]
        upx = np.where(ax >= 0.0, left, right)
        Fx = ax * upx - D * (right - left) / dx

        down = rho[:, :-1]
        up = rho[:, 1:]
        ay = ay_faces[None, :]
        upy = np.where(ay >= 0.0, down, up)
        Gy = ay * upy - D * (up - down) / dy

        rhs[1:-1, 1:-1] = (
            -(Fx[1:, 1:-1] - Fx[:-1, 1:-1]) / dx
            -(Gy[1:-1, 1:] - Gy[1:-1, :-1]) / dy
        )
        return rhs

    u = np.empty((nsteps + 1, nx, ny), dtype=float)
    u[0] = rho0
    rho = rho0.copy()

    for n in range(nsteps):
        dt = float(t[n + 1] - t[n])

        k1 = _rhs_finite_volume(rho)
        stage = rho + dt * k1
        _apply_boundary(stage, t[n + 1])

        k2 = _rhs_finite_volume(stage)
        rho_new = 0.5 * rho + 0.5 * (stage + dt * k2)
        _apply_boundary(rho_new, t[n + 1])

        u[n + 1] = rho_new
        rho = rho_new

    def _continuous_rhs(r):
        uxx = np.empty_like(r)
        uyy = np.empty_like(r)

        uxx[1:-1, :] = (r[2:, :] - 2.0 * r[1:-1, :] + r[:-2, :]) / dx**2
        uxx[0, :] = (2.0 * r[0, :] - 5.0 * r[1, :] + 4.0 * r[2, :] - r[3, :]) / dx**2
        uxx[-1, :] = (2.0 * r[-1, :] - 5.0 * r[-2, :] + 4.0 * r[-3, :] - r[-4, :]) / dx**2

        uyy[:, 1:-1] = (r[:, 2:] - 2.0 * r[:, 1:-1] + r[:, :-2]) / dy**2
        uyy[:, 0] = (2.0 * r[:, 0] - 5.0 * r[:, 1] + 4.0 * r[:, 2] - r[:, 3]) / dy**2
        uyy[:, -1] = (2.0 * r[:, -1] - 5.0 * r[:, -2] + 4.0 * r[:, -3] - r[:, -4]) / dy**2

        qx_arr = lam * x[:, None] * r
        qy_arr = lam * y[None, :] * r

        qx = np.empty_like(r)
        qy = np.empty_like(r)

        qx[1:-1, :] = (qx_arr[2:, :] - qx_arr[:-2, :]) / (2.0 * dx)
        qx[0, :] = (-3.0 * qx_arr[0, :] + 4.0 * qx_arr[1, :] - qx_arr[2, :]) / (2.0 * dx)
        qx[-1, :] = (3.0 * qx_arr[-1, :] - 4.0 * qx_arr[-2, :] + qx_arr[-3, :]) / (2.0 * dx)

        qy[:, 1:-1] = (qy_arr[:, 2:] - qy_arr[:, :-2]) / (2.0 * dy)
        qy[:, 0] = (-3.0 * qy_arr[:, 0] + 4.0 * qy_arr[:, 1] - qy_arr[:, 2]) / (2.0 * dy)
        qy[:, -1] = (3.0 * qy_arr[:, -1] - 4.0 * qy_arr[:, -2] + qy_arr[:, -3]) / (2.0 * dy)

        return D * (uxx + uyy) + qx + qy

    residual = np.empty_like(u)

    if nsteps == 0:
        residual[0] = -_continuous_rhs(u[0])
    else:
        for n in range(nsteps + 1):
            if n == 0:
                ut = (u[1] - u[0]) / (t[1] - t[0])
            elif n == nsteps:
                ut = (u[-1] - u[-2]) / (t[-1] - t[-2])
            else:
                ut = (u[n + 1] - u[n - 1]) / (t[n + 1] - t[n - 1])
            residual[n] = ut - _continuous_rhs(u[n])

    coords = {
        "t": t,
        "x": x,
        "y": y,
    }

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual,
    }
