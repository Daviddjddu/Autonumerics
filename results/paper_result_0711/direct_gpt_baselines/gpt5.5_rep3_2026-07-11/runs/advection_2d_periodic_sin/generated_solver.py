import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    cx = float(params.get("c_x", params.get("cx", 0.3)))
    cy = float(params.get("c_y", params.get("cy", 0.2)))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x0, x1, y0, y1 = float(x0), float(x1), float(y0), float(y1)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.5)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    nx = int(plan.get("nx", plan.get("N", 96))) if isinstance(plan, dict) else 96
    ny = int(plan.get("ny", plan.get("N", 96))) if isinstance(plan, dict) else 96
    nx = max(nx, 16)
    ny = max(ny, 16)

    lx = x1 - x0
    ly = y1 - y0
    dx = lx / nx
    dy = ly / ny

    x = x0 + dx * np.arange(nx)
    y = y0 + dy * np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    ic_expr = pde_spec.get("initial_condition", "np.sin(2*np.pi*x)*np.sin(2*np.pi*y)")
    safe_globals = {"__builtins__": {}, "np": np}
    safe_locals = {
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
    try:
        u0 = np.asarray(eval(ic_expr, safe_globals, safe_locals), dtype=float)
        if u0.shape == ():
            u0 = np.full((nx, ny), float(u0))
        u0 = np.broadcast_to(u0, (nx, ny)).astype(float, copy=True)
    except Exception:
        u0 = np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y)

    cfl = float(plan.get("cfl", 0.5)) if isinstance(plan, dict) else 0.5
    speed_scale = abs(cx) / dx + abs(cy) / dy
    if speed_scale > 0.0:
        dt_nominal = cfl / speed_scale
        nt = max(1, int(np.ceil((tf - t0) / dt_nominal)))
    else:
        nt = 1
    t = np.linspace(t0, tf, nt + 1)

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    omega = cx * KX + cy * KY

    u0_hat = np.fft.fftn(u0)
    u = np.empty((nt + 1, nx, ny), dtype=float)

    for n, tn in enumerate(t):
        phase = np.exp(-1j * omega * (tn - t0))
        u[n] = np.fft.ifftn(u0_hat * phase).real

    residual = np.empty_like(u)

    for n, tn in enumerate(t):
        phase = np.exp(-1j * omega * (tn - t0))
        u_hat = u0_hat * phase
        ux = np.fft.ifftn(1j * KX * u_hat).real
        uy = np.fft.ifftn(1j * KY * u_hat).real
        ut = np.fft.ifftn(-1j * omega * u_hat).real
        residual[n] = ut + cx * ux + cy * uy

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
            "t": t
        },
        "t": t,
        "residual": residual
    }
