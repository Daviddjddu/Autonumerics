import numpy as np

def solve_pde(pde_spec, plan):
    if plan is None:
        plan = {}

    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", params.get("viscosity", 0.01)))

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))
    total_time = tf - t0

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    xb = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 2.0 * np.pi)])
    yb = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 2.0 * np.pi)])
    x_min, x_max = float(xb[0]), float(xb[1])
    y_min, y_max = float(yb[0]), float(yb[1])
    Lx = x_max - x_min
    Ly = y_max - y_min

    nx = int(plan.get("nx", plan.get("N", 64)))
    ny = int(plan.get("ny", plan.get("N", nx)))
    nx = max(16, nx)
    ny = max(16, ny)

    x = x_min + Lx * np.arange(nx) / nx
    y = y_min + Ly * np.arange(ny) / ny
    X, Y = np.meshgrid(x, y, indexing="ij")

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=Ly / ny)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX * KX + KY * KY
    K2_safe = K2.copy()
    K2_safe[0, 0] = 1.0

    cutoff_x = (2.0 / 3.0) * np.max(np.abs(kx))
    cutoff_y = (2.0 / 3.0) * np.max(np.abs(ky))
    dealias = ((np.abs(KX) <= cutoff_x) & (np.abs(KY) <= cutoff_y)).astype(float)

    ic = pde_spec.get("initial_condition", {})
    safe_globals = {"__builtins__": {}}
    safe_locals = {
        "np": np,
        "x": X,
        "y": Y,
        "X": X,
        "Y": Y,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "sqrt": np.sqrt,
    }

    def eval_field(expr, default=0.0):
        if expr is None:
            return np.full((nx, ny), default, dtype=float)
        if isinstance(expr, str):
            val = eval(expr, safe_globals, safe_locals)
        else:
            val = expr
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            arr = np.full((nx, ny), float(arr), dtype=float)
        return arr.reshape((nx, ny))

    u0_raw = eval_field(ic.get("u", ic.get("velocity_x", None)), 0.0)
    v0_raw = eval_field(ic.get("v", ic.get("velocity_y", None)), 0.0)

    mean_u = float(np.mean(u0_raw))
    mean_v = float(np.mean(v0_raw))

    U0_hat = np.fft.fft2(u0_raw)
    V0_hat = np.fft.fft2(v0_raw)
    omega_hat = (1j * KX * V0_hat - 1j * KY * U0_hat) * dealias
    omega_hat[0, 0] = 0.0

    def velocity_from_omega(wh):
        psi_hat = wh / K2_safe
        psi_hat = psi_hat.copy()
        psi_hat[0, 0] = 0.0
        uh = 1j * KY * psi_hat
        vh = -1j * KX * psi_hat
        u = np.fft.ifft2(uh).real + mean_u
        v = np.fft.ifft2(vh).real + mean_v
        return u, v

    def rhs_omega(wh):
        wh = wh * dealias
        u, v = velocity_from_omega(wh)
        ox = np.fft.ifft2(1j * KX * wh).real
        oy = np.fft.ifft2(1j * KY * wh).real
        nonlinear = u * ox + v * oy
        nonlinear_hat = np.fft.fft2(nonlinear) * dealias
        rhs = -nonlinear_hat - nu * K2 * wh
        rhs *= dealias
        rhs[0, 0] = 0.0
        return rhs

    u_speed0 = np.max(np.sqrt(u0_raw * u0_raw + v0_raw * v0_raw))
    dx = Lx / nx
    dy = Ly / ny
    adv_dt = 0.20 * min(dx, dy) / max(u_speed0, 1.0e-12)
    max_k2 = float(np.max(K2 * dealias))
    diff_dt = np.inf if nu <= 0.0 or max_k2 <= 0.0 else 0.75 / (nu * max_k2)
    default_dt = min(0.0025, adv_dt, diff_dt)
    requested_dt = plan.get("dt", None)
    if requested_dt is not None:
        nominal_dt = min(float(requested_dt), adv_dt, diff_dt)
    else:
        nominal_dt = default_dt
    nominal_dt = max(nominal_dt, 1.0e-10)

    if total_time <= 0.0:
        n_steps = 0
        dt = 0.0
        t = np.array([t0], dtype=float)
    else:
        n_steps = int(np.ceil(total_time / nominal_dt))
        n_steps = max(1, n_steps)
        dt = total_time / n_steps
        t = np.linspace(t0, tf, n_steps + 1)
        t[-1] = tf

    u_hist = np.empty((n_steps + 1, 2, nx, ny), dtype=float)
    u_cur, v_cur = velocity_from_omega(omega_hat)
    u_hist[0, 0] = u_cur
    u_hist[0, 1] = v_cur

    wh = omega_hat.copy()
    for n in range(n_steps):
        k1 = rhs_omega(wh)
        k2r = rhs_omega((wh + 0.5 * dt * k1) * dealias)
        k3 = rhs_omega((wh + 0.5 * dt * k2r) * dealias)
        k4 = rhs_omega((wh + dt * k3) * dealias)
        wh = (wh + (dt / 6.0) * (k1 + 2.0 * k2r + 2.0 * k3 + k4)) * dealias
        wh[0, 0] = 0.0
        u_cur, v_cur = velocity_from_omega(wh)
        u_hist[n + 1, 0] = u_cur
        u_hist[n + 1, 1] = v_cur

    dudt = np.empty_like(u_hist)
    if n_steps == 0:
        u = u_hist[0, 0]
        v = u_hist[0, 1]
        uh = np.fft.fft2(u)
        vh = np.fft.fft2(v)
        ux = np.fft.ifft2(1j * KX * uh).real
        uy = np.fft.ifft2(1j * KY * uh).real
        vx = np.fft.ifft2(1j * KX * vh).real
        vy = np.fft.ifft2(1j * KY * vh).real
        lapu = np.fft.ifft2(-K2 * uh).real
        lapv = np.fft.ifft2(-K2 * vh).real
        advx = u * ux + v * uy
        advy = u * vx + v * vy
        advx_hat = np.fft.fft2(advx)
        advy_hat = np.fft.fft2(advy)
        div_adv_hat = 1j * KX * advx_hat + 1j * KY * advy_hat
        p_hat = div_adv_hat / K2_safe
        p_hat[0, 0] = 0.0
        px = np.fft.ifft2(1j * KX * p_hat).real
        py = np.fft.ifft2(1j * KY * p_hat).real
        dudt[0, 0] = -advx - px + nu * lapu
        dudt[0, 1] = -advy - py + nu * lapv
    elif n_steps == 1:
        dudt[0] = (u_hist[1] - u_hist[0]) / dt
        dudt[1] = (u_hist[1] - u_hist[0]) / dt
    else:
        dudt[0] = (u_hist[1] - u_hist[0]) / dt
        dudt[-1] = (u_hist[-1] - u_hist[-2]) / dt
        dudt[1:-1] = (u_hist[2:] - u_hist[:-2]) / (2.0 * dt)

    residual = np.empty_like(u_hist)
    pressure = np.empty((n_steps + 1, nx, ny), dtype=float)

    for n in range(n_steps + 1):
        u = u_hist[n, 0]
        v = u_hist[n, 1]

        uh = np.fft.fft2(u)
        vh = np.fft.fft2(v)

        ux = np.fft.ifft2(1j * KX * uh).real
        uy = np.fft.ifft2(1j * KY * uh).real
        vx = np.fft.ifft2(1j * KX * vh).real
        vy = np.fft.ifft2(1j * KY * vh).real

        lapu = np.fft.ifft2(-K2 * uh).real
        lapv = np.fft.ifft2(-K2 * vh).real

        advx = u * ux + v * uy
        advy = u * vx + v * vy

        advx_hat = np.fft.fft2(advx)
        advy_hat = np.fft.fft2(advy)
        div_adv_hat = 1j * KX * advx_hat + 1j * KY * advy_hat

        p_hat = div_adv_hat / K2_safe
        p_hat[0, 0] = 0.0
        p = np.fft.ifft2(p_hat).real
        pressure[n] = p

        px = np.fft.ifft2(1j * KX * p_hat).real
        py = np.fft.ifft2(1j * KY * p_hat).real

        residual[n, 0] = dudt[n, 0] + advx + px - nu * lapu
        residual[n, 1] = dudt[n, 1] + advy + py - nu * lapv

    coords = {"x": x, "y": y, "t": t}

    return {
        "u": u_hist,
        "coords": coords,
        "t": t,
        "residual": residual,
        "pressure": pressure,
    }
