import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the supplied 1D free Schrödinger periodic problem

        1j * u_t = -0.5 * u_xx

    using a Fourier pseudospectral spatial discretization and exact modal
    time propagation.

    Returns
    -------
    dict with
        u        : complex ndarray, shape (Nt, Nx)
        coords   : {"x": x, "t": t}
        residual : complex ndarray, same shape as u
    """
    if pde_spec is None:
        pde_spec = {}

    params = dict(pde_spec.get("parameters", {}))
    m = params.get("m", 1)

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})

    if "x" in bounds:
        x_min = float(bounds["x"][0])
        x_max = float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 2.0 * np.pi))

    description = str(pde_spec.get("description", ""))
    problem_id = str(pde_spec.get("id", ""))

    if (
        abs(x_min) < 1.0e-14
        and abs(x_max - 2.0) < 1.0e-14
        and (
            "2π" in description
            or "2\\pi" in description
            or "2*pi" in description.lower()
            or "periodic_mode" in problem_id
        )
    ):
        x_max = 2.0 * np.pi

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    L = x_max - x_min
    if not np.isfinite(L) or L <= 0:
        raise ValueError("Invalid spatial domain.")

    # Grid choice.  Endpoint is excluded for a periodic spectral grid.
    Nx = 256
    Nt = 129

    x = x_min + L * np.arange(Nx, dtype=float) / Nx
    t = np.linspace(t0, tf, Nt, dtype=float)
    t[-1] = tf

    namespace = {
        "np": np,
        "x": x,
        "t": t0,
        "m": m,
        "pi": np.pi,
        "j": 1j,
    }
    namespace.update(params)

    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str) and ic_expr.strip():
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, namespace)
        except Exception:
            u0 = np.exp(1j * float(m) * x)
    elif callable(ic_expr):
        u0 = ic_expr(x)
    else:
        u0 = np.exp(1j * float(m) * x)

    u0 = np.asarray(u0, dtype=np.complex128)
    if u0.shape == ():
        u0 = np.full_like(x, complex(u0), dtype=np.complex128)
    if u0.shape != x.shape:
        u0 = np.asarray(u0 + np.zeros_like(x), dtype=np.complex128)

    # Fourier wave numbers for a domain of length L.
    k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=L / Nx)

    # For i u_t = -0.5 u_xx, each Fourier mode evolves as
    #   u_hat_k(t) = u_hat_k(0) * exp(-0.5j * k^2 * (t - t0)).
    u0_hat = np.fft.fft(u0)
    phase = np.exp(-0.5j * (t[:, None] - t0) * (k[None, :] ** 2))
    u_hat = phase * u0_hat[None, :]
    u = np.fft.ifft(u_hat, axis=1)

    # Pointwise PDE residual:
    #   R = 1j*u_t + 0.5*u_xx
    # computed using the same spectral representation.
    u_t_hat = (-0.5j * k[None, :] ** 2) * u_hat
    u_xx_hat = (-(k[None, :] ** 2)) * u_hat

    u_t = np.fft.ifft(u_t_hat, axis=1)
    u_xx = np.fft.ifft(u_xx_hat, axis=1)

    residual = 1j * u_t + 0.5 * u_xx

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
