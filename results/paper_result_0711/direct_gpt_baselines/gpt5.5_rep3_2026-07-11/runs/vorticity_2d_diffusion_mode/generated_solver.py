import numpy as np

def solve_pde(pde_spec, plan=None):
    """
    NumPy-only solver for the 2D periodic vorticity diffusion equation

        omega_t = nu * (omega_xx + omega_yy)

    on a rectangular periodic domain.

    Returns
    -------
    dict with keys:
        u        : ndarray, shape (Nt, Nx, Ny)
        coords   : dict containing 1D arrays x, y, t
        residual : ndarray, same shape as u
    """
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.05))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})

    if "x" in bounds:
        x_min, x_max = map(float, bounds["x"])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))

    if "y" in bounds:
        y_min, y_max = map(float, bounds["y"])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    if "t_span" in pde_spec:
        t0, tf = map(float, pde_spec["t_span"])
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 0.5))

    tf = float(pde_spec.get("final_time", tf))

    Lx = x_max - x_min
    Ly = y_max - y_min

    Nx = 64
    Ny = 64
    Nt = 101

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    t = np.linspace(t0, tf, Nt)
    t[-1] = tf

    X, Y = np.meshgrid(x, y, indexing="ij")

    initial_condition = pde_spec.get(
        "initial_condition",
        "np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)"
    )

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
        "nu": nu,
    }

    try:
        u0 = eval(initial_condition, {"__builtins__": {}}, safe_namespace)
    except Exception:
        u0 = np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y)

    u0 = np.asarray(u0, dtype=float)

    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX * KX + KY * KY

    uhat0 = np.fft.fft2(u0)

    u = np.empty((Nt, Nx, Ny), dtype=float)
    residual = np.empty_like(u)

    for n, tn in enumerate(t):
        dt_from_initial = tn - t0
        factor = np.exp(-nu * K2 * dt_from_initial)
        uhat = uhat0 * factor

        un = np.fft.ifft2(uhat).real
        lap_un = np.fft.ifft2(-K2 * uhat).real
        ut_un = np.fft.ifft2(-nu * K2 * uhat).real

        u[n] = un
        residual[n] = ut_un - nu * lap_un

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
            "t": t,
        },
        "residual": residual,
    }
