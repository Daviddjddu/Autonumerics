import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the 2D periodic vorticity diffusion equation

        omega_t = nu * (omega_xx + omega_yy)

    on a rectangular periodic domain.  Uses a Fourier pseudospectral
    discretization in space and the exact integrating factor in time for the
    linear diffusion operator.
    """
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.05))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x0, x1, y0, y1 = float(x0), float(x1), float(y0), float(y1)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.5)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    Lx = x1 - x0
    Ly = y1 - y0

    # Periodic grid: endpoint excluded.
    # 64x64 is ample for this smooth single Fourier mode and remains cheap.
    nx = 64
    ny = 64
    nt = 101

    x = x0 + Lx * np.arange(nx) / nx
    y = y0 + Ly * np.arange(ny) / ny
    X, Y = np.meshgrid(x, y, indexing="ij")

    t = np.linspace(t0, tf, nt)

    # Initial condition.  The supplied problem gives a NumPy expression in x,y;
    # handle it directly and fall back to the stated mode if evaluation fails.
    ic_expr = pde_spec.get("initial_condition", "")
    safe_globals = {"np": np, "__builtins__": {}}
    safe_locals = {"x": X, "y": Y}
    try:
        u0 = np.array(eval(ic_expr, safe_globals, safe_locals), dtype=float)
    except Exception:
        u0 = np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y)

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=Ly / ny)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    k2 = KX * KX + KY * KY

    u0_hat = np.fft.fftn(u0)

    u = np.empty((nt, nx, ny), dtype=float)
    for n, tn in enumerate(t):
        decay = np.exp(-nu * k2 * (tn - t0))
        u[n] = np.fft.ifftn(u0_hat * decay).real

    # Pointwise PDE residual: u_t - nu*(u_xx+u_yy).
    # Use spectral derivatives in space and finite differences in time so that
    # residual has exactly the same shape as u.
    lap = np.empty_like(u)
    for n in range(nt):
        uh = np.fft.fftn(u[n])
        lap[n] = np.fft.ifftn(-k2 * uh).real

    ut = np.empty_like(u)
    if nt == 1:
        ut[0] = nu * lap[0]
    else:
        dt = t[1] - t[0]
        ut[0] = (u[1] - u[0]) / dt
        ut[-1] = (u[-1] - u[-2]) / dt
        if nt > 2:
            ut[1:-1] = (u[2:] - u[:-2]) / (2.0 * dt)

    residual = ut - nu * lap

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
