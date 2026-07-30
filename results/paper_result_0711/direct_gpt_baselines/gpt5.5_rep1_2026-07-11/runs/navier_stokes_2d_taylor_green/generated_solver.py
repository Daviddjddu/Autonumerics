import numpy as np

def solve_pde(pde_spec, plan):
    if plan is None:
        plan = {}

    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.01))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 2.0 * np.pi)])
    y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 2.0 * np.pi)])
    x0, x1, y0, y1 = float(x0), float(x1), float(y0), float(y1)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    grid_plan = plan.get("grid", {}) if isinstance(plan.get("grid", {}), dict) else {}
    nx = int(plan.get("nx", grid_plan.get("nx", grid_plan.get("N", 64))))
    ny = int(plan.get("ny", grid_plan.get("ny", grid_plan.get("N", nx))))
    nx = max(16, nx)
    ny = max(16, ny)

    lx = x1 - x0
    ly = y1 - y0
    dx = lx / nx
    dy = ly / ny

    x = x0 + dx * np.arange(nx)
    y = y0 + dy * np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing="xy")

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="xy")
    K2 = KX * KX + KY * KY
    invK2 = np.zeros_like(K2)
    invK2[K2 > 0.0] = 1.0 / K2[K2 > 0.0]

    cutoff_x = (nx / 3.0) * (2.0 * np.pi / lx)
    cutoff_y = (ny / 3.0) * (2.0 * np.pi / ly)
    dealias = ((np.abs(KX) <= cutoff_x) & (np.abs(KY) <= cutoff_y)).astype(float)

    init = pde_spec.get("initial_condition", {})
    safe_env = {
        "__builtins__": {},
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
    }

    def eval_initial(expr, default):
        if expr is None:
            return np.array(default, dtype=float)
        if isinstance(expr, str):
            return np.array(eval(expr, safe_env), dtype=float)
        if callable(expr):
            return np.array(expr(X, Y), dtype=float)
        return np.array(expr, dtype=float)

    u0 = eval_initial(init.get("u", None), np.zeros_like(X))
    v0 = eval_initial(init.get("v", None), np.zeros_like(X))

    if u0.shape == ():
        u0 = np.full_like(X, float(u0))
    if v0.shape == ():
        v0 = np.full_like(X, float(v0))

    mean_u = float(np.mean(u0))
    mean_v = float(np.mean(v0))

    u0_hat = np.fft.fft2(u0)
    v0_hat = np.fft.fft2(v0)
    omega_hat = 1j * KX * v0_hat - 1j * KY * u0_hat
    omega_hat *= dealias

    def velocity_from_vorticity(ohat):
        psi_hat = ohat * invK2
        u_hat = 1j * KY * psi_hat
        v_hat = -1j * KX * psi_hat
        u = np.fft.ifft2(u_hat).real + mean_u
        v = np.fft.ifft2(v_hat).real + mean_v
        return u, v

    def vorticity_rhs(ohat):
        ohat = ohat * dealias
        u, v = velocity_from_vorticity(ohat)
        omega_x = np.fft.ifft2(1j * KX * ohat).real
        omega_y = np.fft.ifft2(1j * KY * ohat).real
        adv = u * omega_x + v * omega_y
        adv_hat = np.fft.fft2(adv) * dealias
        return -adv_hat - nu * K2 * ohat

    u_start, v_start = velocity_from_vorticity(omega_hat)
    umax = max(float(np.max(np.sqrt(u_start * u_start + v_start * v_start))), 1.0e-12)
    max_k2 = max(float(np.max(K2)), 1.0)

    dt_adv = 0.25 * min(dx, dy) / umax
    dt_diff = 0.50 / max(nu * max_k2, 1.0e-14)
    dt_nominal = min(float(plan.get("dt", 0.005)), dt_adv, dt_diff)

    total_time = tf - t0
    if total_time < 0.0:
        raise ValueError("final_time must be greater than or equal to the initial time")

    if total_time == 0.0:
        nsteps = 0
        dt = 0.0
    else:
        nsteps = int(np.ceil(total_time / dt_nominal))
        nsteps = max(1, nsteps)
        dt = total_time / nsteps

    times = t0 + dt * np.arange(nsteps + 1, dtype=float)
    if len(times) > 0:
        times[-1] = tf

    u_hist = np.empty((nsteps + 1, 2, ny, nx), dtype=float)
    u_now, v_now = velocity_from_vorticity(omega_hat)
    u_hist[0, 0] = u_now
    u_hist[0, 1] = v_now

    for n in range(1, nsteps + 1):
        k1 = vorticity_rhs(omega_hat)
        k2r = vorticity_rhs(omega_hat + 0.5 * dt * k1)
        k3 = vorticity_rhs(omega_hat + 0.5 * dt * k2r)
        k4 = vorticity_rhs(omega_hat + dt * k3)
        omega_hat = omega_hat + (dt / 6.0) * (k1 + 2.0 * k2r + 2.0 * k3 + k4)
        omega_hat *= dealias
        u_now, v_now = velocity_from_vorticity(omega_hat)
        u_hist[n, 0] = u_now
        u_hist[n, 1] = v_now

    def pressure_gradient_and_spatial_terms(u, v):
        uh = np.fft.fft2(u)
        vh = np.fft.fft2(v)

        ux = np.fft.ifft2(1j * KX * uh).real
        uy = np.fft.ifft2(1j * KY * uh).real
        vx = np.fft.ifft2(1j * KX * vh).real
        vy = np.fft.ifft2(1j * KY * vh).real

        adv_u = u * ux + v * uy
        adv_v = u * vx + v * vy

        auh = np.fft.fft2(adv_u)
        avh = np.fft.fft2(adv_v)
        div_adv_hat = 1j * KX * auh + 1j * KY * avh
        p_hat = div_adv_hat * invK2
        p_hat[0, 0] = 0.0

        px = np.fft.ifft2(1j * KX * p_hat).real
        py = np.fft.ifft2(1j * KY * p_hat).real

        lap_u = np.fft.ifft2(-K2 * uh).real
        lap_v = np.fft.ifft2(-K2 * vh).real

        return adv_u, adv_v, px, py, lap_u, lap_v

    dudt = np.zeros_like(u_hist)
    if nsteps == 0:
        u = u_hist[0, 0]
        v = u_hist[0, 1]
        adv_u, adv_v, px, py, lap_u, lap_v = pressure_gradient_and_spatial_terms(u, v)
        auh = np.fft.fft2(adv_u)
        avh = np.fft.fft2(adv_v)
        grad_part_u_hat = KX * (KX * auh + KY * avh) * invK2
        grad_part_v_hat = KY * (KX * auh + KY * avh) * invK2
        p_adv_u_hat = auh - grad_part_u_hat
        p_adv_v_hat = avh - grad_part_v_hat
        dudt[0, 0] = np.fft.ifft2(-p_adv_u_hat - nu * K2 * np.fft.fft2(u)).real
        dudt[0, 1] = np.fft.ifft2(-p_adv_v_hat - nu * K2 * np.fft.fft2(v)).real
    elif nsteps == 1:
        dudt[0] = (u_hist[1] - u_hist[0]) / dt
        dudt[1] = dudt[0]
    else:
        dudt[1:-1] = (u_hist[2:] - u_hist[:-2]) / (2.0 * dt)
        dudt[0] = (-3.0 * u_hist[0] + 4.0 * u_hist[1] - u_hist[2]) / (2.0 * dt)
        dudt[-1] = (3.0 * u_hist[-1] - 4.0 * u_hist[-2] + u_hist[-3]) / (2.0 * dt)

    residual = np.empty_like(u_hist)
    for n in range(nsteps + 1):
        u = u_hist[n, 0]
        v = u_hist[n, 1]
        adv_u, adv_v, px, py, lap_u, lap_v = pressure_gradient_and_spatial_terms(u, v)
        residual[n, 0] = dudt[n, 0] + adv_u + px - nu * lap_u
        residual[n, 1] = dudt[n, 1] + adv_v + py - nu * lap_v

    coords = {"x": x, "y": y, "t": times}

    return {
        "u": u_hist,
        "coords": coords,
        "t": times,
        "residual": residual,
    }
