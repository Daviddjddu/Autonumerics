import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    lam = float(params.get("lambda", params.get("lam", 1.0)))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = map(float, bounds["x"])
    else:
        x_min = float(domain.get("x_min", -float(params.get("L", 6.0))))
        x_max = float(domain.get("x_max", float(params.get("L", 6.0))))
    if "y" in bounds:
        y_min, y_max = map(float, bounds["y"])
    else:
        y_min = float(domain.get("y_min", -float(params.get("L", 6.0))))
        y_max = float(domain.get("y_max", float(params.get("L", 6.0))))

    if "t_span" in pde_spec:
        t0, tf = map(float, pde_spec["t_span"])
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 1.0))

    plan = {} if plan is None else plan
    ts_plan = plan.get("time_stepping", {}) if isinstance(plan, dict) else {}

    nx = int(plan.get("nx", plan.get("N", 81))) if isinstance(plan, dict) else 81
    ny = int(plan.get("ny", nx)) if isinstance(plan, dict) else nx
    nx = max(nx, 20)
    ny = max(ny, 20)

    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny

    x = x_min + (np.arange(nx) + 0.5) * dx
    y = y_min + (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")

    ic_expr = pde_spec.get("initial_condition", "")
    if isinstance(ic_expr, str) and ic_expr.strip():
        local_dict = {
            "np": np,
            "x": X,
            "y": Y,
            "X": X,
            "Y": Y,
            "D": D,
            "lambda": lam,
            "lam": lam,
            "L": float(params.get("L", max(abs(x_min), abs(x_max), abs(y_min), abs(y_max))))
        }
        try:
            u0 = np.asarray(eval(ic_expr, {"__builtins__": {}}, local_dict), dtype=float)
            if u0.shape == ():
                u0 = np.full((nx, ny), float(u0), dtype=float)
        except Exception:
            u0 = (1.0 / (2.0 * np.pi)) * np.exp(-0.5 * (X * X + Y * Y))
    else:
        u0 = (1.0 / (2.0 * np.pi)) * np.exp(-0.5 * (X * X + Y * Y))

    if u0.shape != (nx, ny):
        u0 = np.reshape(u0, (nx, ny))

    bc_spec = pde_spec.get("boundary_conditions", {})
    bc_values = bc_spec.get("values", "") if isinstance(bc_spec, dict) else ""

    def boundary_value(t, xb, yb):
        if isinstance(bc_values, (int, float)):
            return np.asarray(bc_values + np.zeros_like(xb), dtype=float)
        if isinstance(bc_values, str) and bc_values.strip():
            local_dict = {
                "np": np,
                "x": xb,
                "y": yb,
                "t": t,
                "D": D,
                "lambda": lam,
                "lam": lam,
                "L": float(params.get("L", max(abs(x_min), abs(x_max), abs(y_min), abs(y_max))))
            }
            try:
                val = eval(bc_values, {"__builtins__": {}}, local_dict)
                return np.asarray(val + np.zeros_like(xb), dtype=float)
            except Exception:
                return np.zeros_like(xb, dtype=float)
        return np.zeros_like(xb, dtype=float)

    x_faces = x_min + np.arange(nx + 1) * dx
    y_faces = y_min + np.arange(ny + 1) * dy

    def rhs(rho, t):
        rho = np.asarray(rho, dtype=float)
        Fx = np.empty((nx + 1, ny), dtype=float)
        Fy = np.empty((nx, ny + 1), dtype=float)

        xf_int = x_faces[1:-1]
        vx_int = -lam * xf_int
        rho_left = rho[:-1, :]
        rho_right = rho[1:, :]
        up = np.where(vx_int[:, None] >= 0.0, rho_left, rho_right)
        Fx[1:-1, :] = -D * (rho_right - rho_left) / dx + vx_int[:, None] * up

        yy = y
        bv_left = boundary_value(t, np.full_like(yy, x_min), yy)
        vx_left = -lam * x_min
        up_left = np.where(vx_left >= 0.0, bv_left, rho[0, :])
        Fx[0, :] = -D * (rho[0, :] - bv_left) / (0.5 * dx) + vx_left * up_left

        bv_right = boundary_value(t, np.full_like(yy, x_max), yy)
        vx_right = -lam * x_max
        up_right = np.where(vx_right >= 0.0, rho[-1, :], bv_right)
        Fx[-1, :] = -D * (bv_right - rho[-1, :]) / (0.5 * dx) + vx_right * up_right

        yf_int = y_faces[1:-1]
        vy_int = -lam * yf_int
        rho_down = rho[:, :-1]
        rho_upcell = rho[:, 1:]
        upy = np.where(vy_int[None, :] >= 0.0, rho_down, rho_upcell)
        Fy[:, 1:-1] = -D * (rho_upcell - rho_down) / dy + vy_int[None, :] * upy

        xx = x
        bv_bottom = boundary_value(t, xx, np.full_like(xx, y_min))
        vy_bottom = -lam * y_min
        up_bottom = np.where(vy_bottom >= 0.0, bv_bottom, rho[:, 0])
        Fy[:, 0] = -D * (rho[:, 0] - bv_bottom) / (0.5 * dy) + vy_bottom * up_bottom

        bv_top = boundary_value(t, xx, np.full_like(xx, y_max))
        vy_top = -lam * y_max
        up_top = np.where(vy_top >= 0.0, rho[:, -1], bv_top)
        Fy[:, -1] = -D * (bv_top - rho[:, -1]) / (0.5 * dy) + vy_top * up_top

        return -(Fx[1:, :] - Fx[:-1, :]) / dx - (Fy[:, 1:] - Fy[:, :-1]) / dy

    max_vx = max(abs(lam * x_min), abs(lam * x_max), 1.0e-14)
    max_vy = max(abs(lam * y_min), abs(lam * y_max), 1.0e-14)
    diff_rate = 2.0 * D * (1.0 / dx**2 + 1.0 / dy**2)
    adv_rate = max_vx / dx + max_vy / dy
    dt_stable = 0.45 / (diff_rate + adv_rate + abs(2.0 * lam) + 1.0e-14)

    user_dt = ts_plan.get("dt", None) if isinstance(ts_plan, dict) else None
    if user_dt is None and isinstance(plan, dict):
        user_dt = plan.get("dt", None)

    if user_dt is not None:
        dt_nominal = min(float(user_dt), dt_stable)
    else:
        dt_nominal = dt_stable

    nsteps = max(1, int(np.ceil((tf - t0) / dt_nominal)))
    dt = (tf - t0) / nsteps

    nout_req = None
    if isinstance(plan, dict):
        nout_req = plan.get("nt", plan.get("n_outputs", None))
    if nout_req is None and isinstance(ts_plan, dict):
        nout_req = ts_plan.get("nt", ts_plan.get("n_outputs", None))
    if nout_req is None:
        nout = min(nsteps + 1, 101)
    else:
        nout = int(nout_req)
        nout = max(2, min(nout, nsteps + 1))

    save_steps = np.unique(np.rint(np.linspace(0, nsteps, nout)).astype(int))
    if save_steps[0] != 0:
        save_steps = np.concatenate(([0], save_steps))
    if save_steps[-1] != nsteps:
        save_steps = np.concatenate((save_steps, [nsteps]))
    nout = len(save_steps)

    u_hist = np.empty((nout, nx, ny), dtype=float)
    t_hist = np.empty(nout, dtype=float)

    rho = np.array(u0, dtype=float, copy=True)
    rho = np.maximum(rho, 0.0)
    u_hist[0] = rho
    t_hist[0] = t0

    save_idx = 1
    for step in range(1, nsteps + 1):
        t = t0 + (step - 1) * dt

        k1 = rhs(rho, t)
        r1 = rho + dt * k1

        k2 = rhs(r1, t + dt)
        r2 = 0.75 * rho + 0.25 * (r1 + dt * k2)

        k3 = rhs(r2, t + 0.5 * dt)
        rho = (1.0 / 3.0) * rho + (2.0 / 3.0) * (r2 + dt * k3)

        rho = np.maximum(rho, 0.0)

        if save_idx < nout and step == save_steps[save_idx]:
            u_hist[save_idx] = rho
            t_hist[save_idx] = t0 + step * dt
            save_idx += 1

    t_hist[-1] = tf

    residual = np.empty_like(u_hist)
    spatial = np.empty_like(u_hist)
    for k in range(nout):
        spatial[k] = rhs(u_hist[k], t_hist[k])

    if nout == 1:
        residual[0] = -spatial[0]
    else:
        residual[0] = (u_hist[1] - u_hist[0]) / (t_hist[1] - t_hist[0]) - spatial[0]
        residual[-1] = (u_hist[-1] - u_hist[-2]) / (t_hist[-1] - t_hist[-2]) - spatial[-1]
        for k in range(1, nout - 1):
            residual[k] = (u_hist[k + 1] - u_hist[k - 1]) / (t_hist[k + 1] - t_hist[k - 1]) - spatial[k]

    return {
        "u": u_hist,
        "coords": {
            "t": t_hist,
            "x": x,
            "y": y
        },
        "t": t_hist,
        "residual": residual
    }
