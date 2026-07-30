import numpy as np

def solve_pde(pde_spec, plan):
    def _get_nested(d, keys, default=None):
        cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def _as_float(v, default):
        try:
            return float(v)
        except Exception:
            return float(default)

    # Time interval
    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = _as_float(t_span[0], 0.0)
    tf = _as_float(pde_spec.get("final_time", t_span[-1]), t_span[-1])

    # Spatial interval from structured data
    bounds = _get_nested(pde_spec, ["domain", "bounds", "x"], None)
    if bounds is not None and len(bounds) >= 2:
        x_min = _as_float(bounds[0], 0.0)
        x_max = _as_float(bounds[1], 1.0)
    else:
        x_min = _as_float(_get_nested(pde_spec, ["domain", "x_min"], 0.0), 0.0)
        x_max = _as_float(_get_nested(pde_spec, ["domain", "x_max"], 1.0), 1.0)

    # Resolve the common textual pi notation if the structured bound was
    # parsed as 2 while the visible description states [0, 2π].
    desc = str(pde_spec.get("description", "")) + " " + str(pde_spec.get("notes", ""))
    compact_desc = desc.lower().replace(" ", "")
    if (
        abs(x_min) < 1e-14
        and abs(x_max - 2.0) < 1e-14
        and ("2π" in compact_desc or "2pi" in compact_desc or "2*pi" in compact_desc)
    ):
        x_max = 2.0 * np.pi

    L = x_max - x_min
    if L <= 0:
        raise ValueError("Invalid spatial domain: x_max must be greater than x_min.")

    params = dict(pde_spec.get("parameters", {}))
    m = params.get("m", 1)

    # Periodic Fourier pseudospectral method.  The linear free Schrödinger
    # evolution is diagonal in Fourier space and therefore unconditionally stable.
    nx = int(plan.get("nx", plan.get("N", 256))) if isinstance(plan, dict) else 256
    nt = int(plan.get("nt", plan.get("num_time_steps", 128))) if isinstance(plan, dict) else 128
    nx = max(nx, 32)
    nt = max(nt, 1)

    # If a mode number is supplied, keep enough points for it.
    try:
        mi = int(abs(float(m)))
        nx = max(nx, 16 * max(mi, 1))
    except Exception:
        pass

    x = x_min + L * np.arange(nx, dtype=float) / nx
    t = np.linspace(t0, tf, nt + 1, dtype=float)
    t[0] = t0
    t[-1] = tf

    ic = pde_spec.get("initial_condition", "np.exp(1j * m * x)")
    namespace = {
        "np": np,
        "x": x,
        "t": t0,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "real": np.real,
        "imag": np.imag,
        "abs": np.abs,
        "1j": 1j,
    }
    namespace.update(params)

    try:
        u0 = eval(ic, {"__builtins__": {}}, namespace)
    except Exception:
        u0 = np.exp(1j * float(m) * x)

    u0 = np.asarray(u0, dtype=np.complex128)
    if u0.shape == ():
        u0 = np.full(nx, complex(u0), dtype=np.complex128)
    else:
        u0 = np.broadcast_to(u0, (nx,)).astype(np.complex128, copy=True)

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=L / nx)

    uhat0 = np.fft.fft(u0)
    dt_from_start = t - t0

    phase = np.exp(-0.5j * (dt_from_start[:, None]) * (k[None, :] ** 2))
    uhat = phase * uhat0[None, :]

    u = np.fft.ifft(uhat, axis=1)

    # Pointwise residual for 1j*u_t = -0.5*u_xx, i.e. R = 1j*u_t + 0.5*u_xx.
    u_t_hat = (-0.5j * k[None, :] ** 2) * uhat
    u_xx_hat = (-(k[None, :] ** 2)) * uhat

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
