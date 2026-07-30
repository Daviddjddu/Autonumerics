import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only pseudo-spectral solver for the 2D periodic incompressible
    Navier-Stokes equations.

    Returns
    -------
    dict with:
        u        : array, shape (nt, 2, nx, ny), velocity snapshots
        coords   : dict with x, y, t arrays
        residual : array, same shape as u, pointwise momentum residual
    """
    if plan is None:
        plan = {}

    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", params.get("viscosity", 0.01)))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 2.0 * np.pi)])
    y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 2.0 * np.pi)])
    x0, x1, y0, y1 = float(x0), float(x1), float(y0), float(y1)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    grid_spec = plan.get("grid", plan.get("spatial_grid", {}))
    nx = int(grid_spec.get("nx", grid_spec.get("N", plan.get("nx", 64))))
    ny = int(grid_spec.get("ny", grid_spec.get("N", plan.get("ny", 64))))
    nx = max(nx, 16)
    ny = max(ny, 16)

    lx = x1 - x0
    ly = y1 - y0
    dx = lx / nx
    dy = ly / ny

    x = x0 + dx * np.arange(nx)
    y = y0 + dy * np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    safe_env = {
        "np": np,
        "x": X,
        "y": Y,
        "t": t0,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "pi": np.pi,
    }

    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", "0*x")
    v_expr = ic.get("v", "0*x")

    def _eval_expr(expr):
        if isinstance(expr, (int, float)):
            return np.full((nx, ny), float(expr), dtype=float)
        arr = eval(str(expr), {"__builtins__": {}}, safe_env)
        arr = np.asarray(arr, dtype=float)
        if arr.shape == ():
            arr = np.full((nx, ny), float(arr), dtype=float)
        return arr

    u0 = _eval_expr(u_expr)
    v0 = _eval_expr(v_expr)

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX * KX + KY * KY
    invK2 = np.zeros_like(K2)
    invK2[K2 > 0.0] = 1.0 / K2[K2 > 0.0]

    cutx = (nx // 3) * (2.0 * np.pi / lx)
    cuty = (ny // 3) * (2.0 * np.pi / ly)
    dealias = ((np.abs(KX) <= cutx + 1e-14) & (np.abs(KY) <= cuty + 1e-14)).astype(float)

    def fft2(a):
        return np.fft.fft2(a)

    def ifft2(a_hat):
        return np.fft.ifft2(a_hat).real

    def project_hat(uh, vh):
        dot = (KX * uh + KY * vh) * invK2
        up = uh - KX * dot
        vp = vh - KY * dot
        up[0, 0] = uh[0, 0]
        vp[0, 0] = vh[0, 0]
        return up, vp

    def project_state(q):
        uh = fft2(q[0])
        vh = fft2(q[1])
        uh, vh = project_hat(uh, vh)
        return np.stack((ifft2(uh), ifft2(vh)), axis=0)

    def spectral_derivatives(q):
        u = q[0]
        v = q[1]
        uh = fft2(u)
        vh = fft2(v)

        ux = ifft2(1j * KX * uh)
        uy = ifft2(1j * KY * uh)
        vx = ifft2(1j * KX * vh)
        vy = ifft2(1j * KY * vh)

        lapu = ifft2(-K2 * uh)
        lapv = ifft2(-K2 * vh)

        return uh, vh, ux, uy, vx, vy, lapu, lapv

    def nonlinear_hat(q):
        u = q[0]
        v = q[1]
        _, _, ux, uy, vx, vy, _, _ = spectral_derivatives(q)

        advu = u * ux + v * uy
        advv = u * vx + v * vy

        advu_hat = fft2(advu) * dealias
        advv_hat = fft2(advv) * dealias
        return advu_hat, advv_hat

    def rhs(q):
        uh = fft2(q[0])
        vh = fft2(q[1])

        advu_hat, advv_hat = nonlinear_hat(q)

        rh_u = -advu_hat - nu * K2 * uh
        rh_v = -advv_hat - nu * K2 * vh
        rh_u, rh_v = project_hat(rh_u, rh_v)

        return np.stack((ifft2(rh_u), ifft2(rh_v)), axis=0)

    def rk4_step(q, dt):
        k1 = rhs(q)
        k2 = rhs(q + 0.5 * dt * k1)
        k3 = rhs(q + 0.5 * dt * k2)
        k4 = rhs(q + dt * k3)
        qn = q + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return project_state(qn)

    def momentum_residual(q):
        ut = rhs(q)

        uh, vh, _, _, _, _, lapu, lapv = spectral_derivatives(q)
        advu_hat, advv_hat = nonlinear_hat(q)

        div_adv_hat = 1j * (KX * advu_hat + KY * advv_hat)
        p_hat = div_adv_hat * invK2
        p_hat[0, 0] = 0.0

        px = ifft2(1j * KX * p_hat)
        py = ifft2(1j * KY * p_hat)

        advu = ifft2(advu_hat)
        advv = ifft2(advv_hat)

        ru = ut[0] + advu + px - nu * lapu
        rv = ut[1] + advv + py - nu * lapv
        return np.stack((ru, rv), axis=0)

    q = np.stack((u0, v0), axis=0)
    q = project_state(q)

    total_time = tf - t0
    if total_time < 0:
        raise ValueError("final_time must be greater than or equal to initial time")

    if total_time == 0.0:
        ts = np.array([t0], dtype=float)
        us = q[None, ...]
        residual = momentum_residual(q)[None, ...]
        return {
            "u": us,
            "coords": {"x": x, "y": y, "t": ts},
            "t": ts,
            "residual": residual,
        }

    max_speed = float(np.max(np.sqrt(q[0] * q[0] + q[1] * q[1])))
    if max_speed <= 1e-14:
        max_speed = 1e-14

    kmax2 = float(np.max(K2))
    dt_adv = 0.35 * min(dx, dy) / max_speed
    dt_diff = 1.5 / max(nu * kmax2, 1e-14)
    dt_accuracy = total_time / float(plan.get("min_time_steps", 200))
    dt_user = plan.get("dt", plan.get("time_step", None))

    if dt_user is not None:
        dt_target = min(float(dt_user), dt_adv, dt_diff)
    else:
        dt_target = min(dt_accuracy, dt_adv, dt_diff)

    nsteps = int(np.ceil(total_time / dt_target))
    nsteps = max(nsteps, 1)
    dt = total_time / nsteps

    ts = np.empty(nsteps + 1, dtype=float)
    us = np.empty((nsteps + 1, 2, nx, ny), dtype=float)

    ts[0] = t0
    us[0] = q

    t = t0
    for n in range(1, nsteps + 1):
        if n == nsteps:
            step_dt = tf - t
        else:
            step_dt = dt
        q = rk4_step(q, step_dt)
        t = t + step_dt
        ts[n] = t
        us[n] = q

    ts[-1] = tf

    residual = np.empty_like(us)
    for n in range(nsteps + 1):
        residual[n] = momentum_residual(us[n])

    return {
        "u": us,
        "coords": {"x": x, "y": y, "t": ts},
        "t": ts,
        "residual": residual,
    }
