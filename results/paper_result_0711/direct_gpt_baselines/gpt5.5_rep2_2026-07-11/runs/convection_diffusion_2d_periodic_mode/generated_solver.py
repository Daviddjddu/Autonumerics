import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.0))
    c_y = float(params.get("c_y", 0.0))
    nu = float(params.get("nu", 0.0))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_min), float(x_max)
    y_min, y_max = float(y_min), float(y_max)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    Nx = int(plan.get("Nx", plan.get("nx", 128))) if isinstance(plan, dict) else 128
    Ny = int(plan.get("Ny", plan.get("ny", 128))) if isinstance(plan, dict) else 128
    Nt = int(plan.get("Nt", plan.get("nt", 101))) if isinstance(plan, dict) else 101

    Nx = max(Nx, 8)
    Ny = max(Ny, 8)
    Nt = max(Nt, 2)

    Lx = x_max - x_min
    Ly = y_max - y_min

    x = x_min + Lx * np.arange(Nx) / Nx
    y = y_min + Ly * np.arange(Ny) / Ny
    t = np.linspace(t0, tf, Nt)
    t[-1] = tf

    X, Y = np.meshgrid(x, y, indexing="ij")

    ic_expr = pde_spec.get("initial_condition", "0.0")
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
        "abs": np.abs,
    }

    try:
        u0 = eval(ic_expr, safe_globals, safe_locals)
    except Exception:
        u0 = np.zeros((Nx, Ny), dtype=float)

    u0 = np.asarray(u0, dtype=float)
    if u0.shape == ():
        u0 = np.full((Nx, Ny), float(u0), dtype=float)
    elif u0.shape != (Nx, Ny):
        u0 = np.broadcast_to(u0, (Nx, Ny)).astype(float, copy=True)

    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")

    lam = -(nu * (KX * KX + KY * KY)) - 1j * (c_x * KX + c_y * KY)

    u0_hat = np.fft.fft2(u0)

    u = np.empty((Nt, Nx, Ny), dtype=float)
    residual = np.empty_like(u)

    for n, tn in enumerate(t):
        dt = tn - t0
        factor = np.exp(lam * dt)
        u_hat = u0_hat * factor
        u[n] = np.fft.ifft2(u_hat).real

        ut_hat = lam * u_hat
        ux_hat = 1j * KX * u_hat
        uy_hat = 1j * KY * u_hat
        lap_hat = -(KX * KX + KY * KY) * u_hat
        res_hat = ut_hat + c_x * ux_hat + c_y * uy_hat - nu * lap_hat
        residual[n] = np.fft.ifft2(res_hat).real

    return {
        "u": u,
        "coords": {
            "t": t,
            "x": x,
            "y": y
        },
        "t": t,
        "residual": residual
    }
