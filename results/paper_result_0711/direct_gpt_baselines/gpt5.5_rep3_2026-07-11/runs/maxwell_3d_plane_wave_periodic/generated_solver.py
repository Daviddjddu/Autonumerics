import numpy as np


def solve_pde(pde_spec, plan):
    def _bounds(spec, name):
        dom = spec.get("domain", {})
        if "bounds" in dom and name in dom["bounds"]:
            return float(dom["bounds"][name][0]), float(dom["bounds"][name][1])
        return float(dom.get(name + "_min", 0.0)), float(dom.get(name + "_max", 2.0 * np.pi))

    def _plan_value(keys, default):
        cur = plan if isinstance(plan, dict) else {}
        for k in keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return default
        return cur

    def _eval_vector(expr, X, Y, Z):
        shape = X.shape
        if expr is None:
            return np.zeros((3,) + shape, dtype=float)

        env = {
            "__builtins__": {},
        }
        loc = {
            "np": np,
            "numpy": np,
            "x": X,
            "y": Y,
            "z": Z,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
        }

        if isinstance(expr, str):
            val = eval(expr, env, loc)
        else:
            val = expr

        if not isinstance(val, (tuple, list)):
            arr = np.asarray(val, dtype=float)
            if arr.shape == (3,) + shape:
                return arr
            raise ValueError("Vector initial condition must have three components.")

        if len(val) != 3:
            raise ValueError("Vector initial condition must have three components.")

        out = np.zeros((3,) + shape, dtype=float)
        for j in range(3):
            comp = np.asarray(val[j], dtype=float)
            if comp.shape == ():
                out[j] = float(comp)
            else:
                out[j] = np.broadcast_to(comp, shape)
        return out

    def _cross_k(F, kx, ky, kz):
        return np.stack(
            (
                ky * F[2] - kz * F[1],
                kz * F[0] - kx * F[2],
                kx * F[1] - ky * F[0],
            ),
            axis=0,
        )

    def _project_longitudinal(F, kx, ky, kz, inv_k2):
        dot = kx * F[0] + ky * F[1] + kz * F[2]
        return np.stack((kx * dot * inv_k2, ky * dot * inv_k2, kz * dot * inv_k2), axis=0)

    params = pde_spec.get("parameters", {})
    c = float(params.get("c", 1.0))

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    x0, x1 = _bounds(pde_spec, "x")
    y0, y1 = _bounds(pde_spec, "y")
    z0, z1 = _bounds(pde_spec, "z")

    nx = int(_plan_value(["grid", "nx"], _plan_value(["nx"], 24)))
    ny = int(_plan_value(["grid", "ny"], _plan_value(["ny"], 24)))
    nz = int(_plan_value(["grid", "nz"], _plan_value(["nz"], 24)))
    nt = int(_plan_value(["time_stepping", "num_steps"], _plan_value(["nt"], 40))) + 1

    nx = max(nx, 4)
    ny = max(ny, 4)
    nz = max(nz, 4)
    nt = max(nt, 2)

    Lx = x1 - x0
    Ly = y1 - y0
    Lz = z1 - z0

    x = x0 + Lx * np.arange(nx, dtype=float) / nx
    y = y0 + Ly * np.arange(ny, dtype=float) / ny
    z = z0 + Lz * np.arange(nz, dtype=float) / nz
    t = np.linspace(t0, tf, nt, dtype=float)
    t[0] = t0
    t[-1] = tf

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    ic = pde_spec.get("initial_condition", {})
    E0 = _eval_vector(ic.get("E", ic.get("e", None)), X, Y, Z)
    B0 = _eval_vector(ic.get("B", ic.get("b", None)), X, Y, Z)

    E0_hat = np.fft.fftn(E0, axes=(1, 2, 3))
    B0_hat = np.fft.fftn(B0, axes=(1, 2, 3))

    kx_1d = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)
    ky_1d = 2.0 * np.pi * np.fft.fftfreq(ny, d=Ly / ny)
    kz_1d = 2.0 * np.pi * np.fft.fftfreq(nz, d=Lz / nz)

    kx = kx_1d[:, None, None]
    ky = ky_1d[None, :, None]
    kz = kz_1d[None, None, :]

    k2 = kx * kx + ky * ky + kz * kz
    kmag = np.sqrt(k2)
    inv_k2 = np.zeros_like(k2)
    nonzero = k2 > 0.0
    inv_k2[nonzero] = 1.0 / k2[nonzero]

    E_long = _project_longitudinal(E0_hat, kx, ky, kz, inv_k2)
    B_long = _project_longitudinal(B0_hat, kx, ky, kz, inv_k2)
    E_trans = E0_hat - E_long
    B_trans = B0_hat - B_long

    ik_cross_E0 = 1j * _cross_k(E_trans, kx, ky, kz)
    ik_cross_B0 = 1j * _cross_k(B_trans, kx, ky, kz)

    omega = abs(c) * kmag

    u = np.empty((nt, 2, 3, nx, ny, nz), dtype=float)
    residual = np.empty_like(u)

    fft_axes = (1, 2, 3)

    for n, tn in enumerate(t):
        tau = tn - t0

        coswt = np.cos(omega * tau)
        sinwt = np.sin(omega * tau)

        sincoef = np.zeros_like(kmag)
        nzomega = omega > 0.0
        sincoef[nzomega] = c * sinwt[nzomega] / omega[nzomega]

        E_hat = E_long + coswt * E_trans + sincoef * ik_cross_B0
        B_hat = B_long + coswt * B_trans - sincoef * ik_cross_E0

        dE_hat = -omega * sinwt * E_trans + c * coswt * ik_cross_B0
        dB_hat = -omega * sinwt * B_trans - c * coswt * ik_cross_E0

        curl_E_hat = 1j * _cross_k(E_hat, kx, ky, kz)
        curl_B_hat = 1j * _cross_k(B_hat, kx, ky, kz)

        res_E_hat = dE_hat - c * curl_B_hat
        res_B_hat = dB_hat + c * curl_E_hat

        u[n, 0] = np.fft.ifftn(E_hat, axes=fft_axes).real
        u[n, 1] = np.fft.ifftn(B_hat, axes=fft_axes).real
        residual[n, 0] = np.fft.ifftn(res_E_hat, axes=fft_axes).real
        residual[n, 1] = np.fft.ifftn(res_B_hat, axes=fft_axes).real

    return {
        "u": u,
        "coords": {
            "t": t,
            "x": x,
            "y": y,
            "z": z,
        },
        "residual": residual,
        "field_axis": ["E", "B"],
        "component_axis": ["x", "y", "z"],
    }
