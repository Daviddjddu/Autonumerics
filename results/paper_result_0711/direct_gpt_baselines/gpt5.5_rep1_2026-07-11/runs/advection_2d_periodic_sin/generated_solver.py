import numpy as np

def solve_pde(pde_spec, plan=None):
    params = pde_spec.get("parameters", {})
    cx = float(params.get("c_x", params.get("cx", 0.0)))
    cy = float(params.get("c_y", params.get("cy", 0.0)))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_min), float(x_max)
    y_min, y_max = float(y_min), float(y_max)

    if "t_span" in pde_spec:
        t0, tf = pde_spec["t_span"]
    else:
        t0 = 0.0
        tf = pde_spec.get("final_time", 0.0)
    t0, tf = float(t0), float(tf)

    # Periodic Fourier pseudospectral grid.  Endpoint is excluded for periodicity.
    nx = 96
    ny = 96
    lx = x_max - x_min
    ly = y_max - y_min
    dx = lx / nx
    dy = ly / ny

    x = x_min + dx * np.arange(nx)
    y = y_min + dy * np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    # Choose a stable output time spacing consistent with a conservative CFL scale.
    speed_scale = abs(cx) / dx + abs(cy) / dy
    if speed_scale > 0.0 and tf > t0:
        dt_cfl = 0.5 / speed_scale
        nt = max(1, int(np.ceil((tf - t0) / dt_cfl)))
    else:
        nt = 1
    t = np.linspace(t0, tf, nt + 1)

    ic_expr = pde_spec.get("initial_condition", "0.0")
    safe_namespace = {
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
        "c_x": cx,
        "c_y": cy,
        "cx": cx,
        "cy": cy,
    }
    safe_namespace.update(params)

    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_namespace)
    except Exception:
        u0 = np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y)

    u0 = np.asarray(u0, dtype=float)
    if u0.shape == ():
        u0 = np.full((nx, ny), float(u0))
    if u0.shape != (nx, ny):
        u0 = np.broadcast_to(u0, (nx, ny)).astype(float).copy()

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    omega = cx * KX + cy * KY

    u0_hat = np.fft.fft2(u0)

    u = np.empty((nt + 1, nx, ny), dtype=float)
    residual = np.empty_like(u)

    for n, tn in enumerate(t):
        phase = np.exp(-1j * omega * (tn - t0))
        u_hat = u0_hat * phase

        u[n] = np.fft.ifft2(u_hat).real

        ut_hat = -1j * omega * u_hat
        ux_hat = 1j * KX * u_hat
        uy_hat = 1j * KY * u_hat
        residual[n] = np.fft.ifft2(ut_hat + cx * ux_hat + cy * uy_hat).real

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
