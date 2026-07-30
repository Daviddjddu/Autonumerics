import numpy as np

def solve_pde(pde_spec, plan):
    if pde_spec is None:
        pde_spec = {}
    if plan is None:
        plan = {}

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})

    def _bound(var, idx, default):
        if var in bounds:
            return float(bounds[var][idx])
        return float(domain.get(var + ("_min" if idx == 0 else "_max"), default))

    xmin = _bound("x", 0, 0.0)
    xmax = _bound("x", 1, 2.0 * np.pi)
    ymin = _bound("y", 0, 0.0)
    ymax = _bound("y", 1, 2.0 * np.pi)
    zmin = _bound("z", 0, 0.0)
    zmax = _bound("z", 1, 2.0 * np.pi)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    def _plan_int(keys, default):
        cur = plan
        for k in keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return default
        try:
            return int(cur)
        except Exception:
            return default

    grid_spec = plan.get("grid", plan.get("grid_size", None))
    if isinstance(grid_spec, dict):
        nx = int(grid_spec.get("nx", grid_spec.get("x", 24)))
        ny = int(grid_spec.get("ny", grid_spec.get("y", 24)))
        nz = int(grid_spec.get("nz", grid_spec.get("z", 24)))
    elif isinstance(grid_spec, (list, tuple)) and len(grid_spec) >= 3:
        nx, ny, nz = int(grid_spec[0]), int(grid_spec[1]), int(grid_spec[2])
    elif grid_spec is not None:
        nx = ny = nz = int(grid_spec)
    else:
        nx = _plan_int(["space", "nx"], 24)
        ny = _plan_int(["space", "ny"], 24)
        nz = _plan_int(["space", "nz"], 24)

    nx = max(nx, 4)
    ny = max(ny, 4)
    nz = max(nz, 4)

    nt = int(plan.get("nt", plan.get("time_steps", 41)))
    nt = max(nt, 2)

    x = np.linspace(xmin, xmax, nx, endpoint=False, dtype=float)
    y = np.linspace(ymin, ymax, ny, endpoint=False, dtype=float)
    z = np.linspace(zmin, zmax, nz, endpoint=False, dtype=float)
    t = np.linspace(t0, tf, nt, dtype=float)
    t[-1] = tf

    lx = xmax - xmin
    ly = ymax - ymin
    lz = zmax - zmin
    dx = lx / nx
    dy = ly / ny
    dz = lz / nz

    X = x[:, None, None]
    Y = y[None, :, None]
    Z = z[None, None, :]

    parameters = pde_spec.get("parameters", {})
    c = float(parameters.get("c", 1.0))

    safe_ns = {
        "__builtins__": {},
        "np": np,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "x": X,
        "y": Y,
        "z": Z,
        "t": t0,
    }

    shape = (nx, ny, nz)
    ic = pde_spec.get("initial_condition", {})

    def _vector_initial(name):
        expr = ic.get(name, None)
        if expr is None:
            return np.zeros(shape + (3,), dtype=float)

        if isinstance(expr, str):
            val = eval(expr, safe_ns)
        else:
            val = expr

        if isinstance(val, dict):
            comps = [
                val.get("x", val.get("0", val.get(0, 0.0))),
                val.get("y", val.get("1", val.get(1, 0.0))),
                val.get("z", val.get("2", val.get(2, 0.0))),
            ]
        else:
            comps = list(val)

        if len(comps) != 3:
            raise ValueError("Vector initial condition must have exactly three components.")

        out = np.empty(shape + (3,), dtype=float)
        for j in range(3):
            comp = comps[j]
            if isinstance(comp, str):
                comp = eval(comp, safe_ns)
            comp = np.asarray(comp, dtype=float)
            out[..., j] = np.broadcast_to(comp, shape)
        return out

    E0 = _vector_initial("E")
    B0 = _vector_initial("B")

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz)
    KX = kx[:, None, None]
    KY = ky[None, :, None]
    KZ = kz[None, None, :]
    kabs = np.sqrt(KX * KX + KY * KY + KZ * KZ)
    omega = abs(c) * kabs

    def _fftn_vec(v):
        vh = np.empty(v.shape, dtype=complex)
        for j in range(3):
            vh[..., j] = np.fft.fftn(v[..., j], axes=(0, 1, 2))
        return vh

    def _ifftn_vec(vh):
        v = np.empty(vh.shape, dtype=float)
        for j in range(3):
            v[..., j] = np.fft.ifftn(vh[..., j], axes=(0, 1, 2)).real
        return v

    def _curl_hat(vh):
        out = np.empty_like(vh)
        out[..., 0] = 1j * (KY * vh[..., 2] - KZ * vh[..., 1])
        out[..., 1] = 1j * (KZ * vh[..., 0] - KX * vh[..., 2])
        out[..., 2] = 1j * (KX * vh[..., 1] - KY * vh[..., 0])
        return out

    E0h = _fftn_vec(E0)
    B0h = _fftn_vec(B0)

    Et0h = c * _curl_hat(B0h)
    Bt0h = -c * _curl_hat(E0h)

    u = np.empty((nt, nx, ny, nz, 6), dtype=float)
    residual = np.empty_like(u)

    eps = 1.0e-14

    for n, tn in enumerate(t):
        tau = tn - t0
        coswt0 = np.cos(omega * tau)
        sinwt0 = np.sin(omega * tau)

        sin_over_omega = np.empty_like(omega)
        np.divide(sinwt0, omega, out=sin_over_omega, where=omega > eps)
        sin_over_omega[omega <= eps] = tau

        coswt = coswt0[..., None]
        sow = sin_over_omega[..., None]
        omsin = (omega * sinwt0)[..., None]

        Eh = E0h * coswt + Et0h * sow
        Bh = B0h * coswt + Bt0h * sow

        Eth = -E0h * omsin + Et0h * coswt
        Bth = -B0h * omsin + Bt0h * coswt

        E = _ifftn_vec(Eh)
        B = _ifftn_vec(Bh)

        u[n, ..., 0:3] = E
        u[n, ..., 3:6] = B

        resEh = Eth - c * _curl_hat(Bh)
        resBh = Bth + c * _curl_hat(Eh)

        residual[n, ..., 0:3] = _ifftn_vec(resEh)
        residual[n, ..., 3:6] = _ifftn_vec(resBh)

    coords = {
        "x": x,
        "y": y,
        "z": z,
        "t": t,
    }

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual,
        "components": np.array(["E_x", "E_y", "E_z", "B_x", "B_y", "B_z"]),
    }
