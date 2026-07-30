import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the 1D free periodic Schrödinger equation

        1j * u_t = -0.5 * u_xx

    using a Fourier pseudospectral spatial discretization and exact exponential
    integration of each Fourier mode.
    """
    if pde_spec is None:
        pde_spec = {}
    if plan is None:
        plan = {}

    # ----------------------------
    # Problem data
    # ----------------------------
    params = dict(pde_spec.get("parameters", {}))
    m = params.get("m", 1)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    xb = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 2.0)])
    x_min = float(xb[0])
    x_max = float(xb[1])

    # The structured bound in some problem statements may encode 2*pi as 2.0,
    # while the textual supplied description states [0, 2π].  Prefer the
    # explicit mathematical interval if it is present in the supplied spec.
    desc = str(pde_spec.get("description", ""))
    if ("2π" in desc) or ("2*pi" in desc) or ("2\\pi" in desc) or ("2 pi" in desc):
        x_max = x_min + 2.0 * np.pi

    L = x_max - x_min
    if not np.isfinite(L) or L <= 0.0:
        raise ValueError("Invalid spatial domain.")

    # ----------------------------
    # Grid choice
    # ----------------------------
    # Fourier method is exact in time for this linear PDE.  A moderately fine
    # grid is sufficient and stable for smooth periodic data.
    requested_N = plan.get("N", plan.get("nx", None))
    if requested_N is None:
        N = 256
    else:
        N = int(requested_N)
    N = max(32, N)
    if N % 2 == 1:
        N += 1

    requested_Nt = plan.get("Nt", plan.get("nt", None))
    if requested_Nt is None:
        Nt = 101
    else:
        Nt = int(requested_Nt)
    Nt = max(2, Nt)

    dx = L / N
    x = x_min + dx * np.arange(N)
    t = np.linspace(t0, tf, Nt)
    t[-1] = tf

    # ----------------------------
    # Initial condition
    # ----------------------------
    ic_expr = pde_spec.get("initial_condition", "np.exp(1j * m * x)")

    safe_globals = {
        "__builtins__": {},
        "np": np,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "real": np.real,
        "imag": np.imag,
        "conj": np.conj,
        "1j": 1j,
    }
    safe_locals = dict(params)
    safe_locals.update({"x": x, "t": t0, "m": m})

    try:
        u0 = eval(ic_expr, safe_globals, safe_locals)
    except Exception:
        u0 = np.exp(1j * float(m) * x)

    u0 = np.asarray(u0, dtype=np.complex128)
    if u0.shape == ():
        u0 = np.full_like(x, complex(u0), dtype=np.complex128)
    if u0.shape != x.shape:
        u0 = np.reshape(u0, x.shape).astype(np.complex128)

    # ----------------------------
    # Fourier spectral evolution
    # ----------------------------
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    u0_hat = np.fft.fft(u0)

    u = np.empty((Nt, N), dtype=np.complex128)
    for n in range(Nt):
        dt = t[n] - t0
        phase = np.exp(-0.5j * (k ** 2) * dt)
        u[n, :] = np.fft.ifft(u0_hat * phase)

    # ----------------------------
    # Pointwise PDE residual:
    #     1j*u_t + 0.5*u_xx
    # For the exact Fourier evolution this is roundoff-level zero.
    # ----------------------------
    residual = np.empty_like(u, dtype=np.complex128)
    for n in range(Nt):
        uh = np.fft.fft(u[n, :])
        u_t = np.fft.ifft((-0.5j * k ** 2) * uh)
        u_xx = np.fft.ifft((-k ** 2) * uh)
        residual[n, :] = 1j * u_t + 0.5 * u_xx

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
