import numpy as np

def solve_pde(pde_spec, plan):
    def _get_bounds(spec, name):
        dom = spec.get("domain", {})
        if "bounds" in dom and name in dom["bounds"]:
            return float(dom["bounds"][name][0]), float(dom["bounds"][name][1])
        return float(dom.get(name + "_min")), float(dom.get(name + "_max"))

    def _as_component_array(val, shape):
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return np.full(shape, float(arr), dtype=float)
        return np.broadcast_to(arr, shape).astype(float, copy=True)

    def _eval_vector_expression(expr, X, Y, Z):
        shape = X.shape
        env = {
            "np": np,
            "x": X,
            "y": Y,
            "z": Z,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "pi": np.pi,
        }

        if isinstance(expr, str):
            val = eval(expr, {"__builtins__": {}}, env)
        else:
            val = expr

        if isinstance(val, np.ndarray):
            if val.shape[-1] == 3:
                comps = [val[..., i] for i in range(3)]
            else:
                raise ValueError("Vector initial condition must have 3 components.")
        elif isinstance(val, (tuple, list)) and len(val) == 3:
            comps = list(val)
        else:
            raise ValueError("Vector initial condition must have 3 components.")

        out = np.empty(shape + (3,), dtype=float)
        for j in range(3):
            out[..., j] = _as_component_array(comps[j], shape)
        return out

    def _curl_hat(Vhat, KX, KY, KZ):
        out = np.empty_like(Vhat, dtype=complex)
        out[..., 0] = 1j * (KY * Vhat[..., 2] - KZ * Vhat[..., 1])
        out[..., 1] = 1j * (KZ * Vhat[..., 0] - KX * Vhat[..., 2])
        out[..., 2] = 1j * (KX * Vhat[..., 1] - KY * Vhat[..., 0])
        return out

    def _ifft_vec(Vhat):
        out = np.empty(Vhat.shape, dtype=float)
        out[..., 0] = np.fft.ifftn(Vhat[..., 0], axes=(0, 1, 2)).real
        out[..., 1] = np.fft.ifftn(Vhat[..., 1], axes=(0, 1, 2)).real
        out[..., 2] = np.fft.ifftn(Vhat[..., 2], axes=(0, 1, 2)).real
        return out

    x0, x1 = _get_bounds(pde_spec, "x")
    y0, y1 = _get_bounds(pde_spec, "y")
    z0, z1 = _get_bounds(pde_spec, "z")

    grid_plan = plan.get("grid", {}) if isinstance(plan, dict) else {}
    nx = int(grid_plan.get("nx", grid_plan.get("n_x", 64)))
    ny = int(grid_plan.get("ny", grid_plan.get("n_y", 8)))
    nz = int(grid_plan.get("nz", grid_plan.get("n_z", 8)))

    nx = max(nx, 8)
    ny = max(ny, 4)
    nz = max(nz, 4)

    t0 = float(pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])[0])
    tf = float(pde_spec.get("final_time", pde_spec.get("t_span", [0.0, 1.0])[1]))

    time_plan = plan.get("time_stepping", {}) if isinstance(plan, dict) else {}
    nt = int(time_plan.get("nt", time_plan.get("n_t", 101)))
    nt = max(nt, 2)
    t = np.linspace(t0, tf, nt)
    t[-1] = tf

    Lx = x1 - x0
    Ly = y1 - y0
    Lz = z1 - z0

    dx = Lx / nx
    dy = Ly / ny
    dz = Lz / nz

    x = x0 + dx * np.arange(nx)
    y = y0 + dy * np.arange(ny)
    z = z0 + dz * np.arange(nz)

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    ic = pde_spec.get("initial_condition", {})
    E0 = _eval_vector_expression(ic.get("E", "(0, 0, 0)"), X, Y, Z)
    B0 = _eval_vector_expression(ic.get("B", "(0, 0, 0)"), X, Y, Z)

    E0hat = np.empty(E0.shape, dtype=complex)
    B0hat = np.empty(B0.shape, dtype=complex)
    for j in range(3):
        E0hat[..., j] = np.fft.fftn(E0[..., j], axes=(0, 1, 2))
        B0hat[..., j] = np.fft.fftn(B0[..., j], axes=(0, 1, 2))

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz)

    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = KX * KX + KY * KY + KZ * KZ
    kabs = np.sqrt(k2)
    nonzero = k2 > 0.0

    params = pde_spec.get("parameters", {})
    c = float(params.get("c", 1.0))

    def _project_static_and_transverse(Vhat):
        Vstatic = np.zeros_like(Vhat, dtype=complex)
        kdot = KX * Vhat[..., 0] + KY * Vhat[..., 1] + KZ * Vhat[..., 2]
        alpha = np.zeros_like(kdot, dtype=complex)
        alpha[nonzero] = kdot[nonzero] / k2[nonzero]
        Vstatic[..., 0] = alpha * KX
        Vstatic[..., 1] = alpha * KY
        Vstatic[..., 2] = alpha * KZ

        zero_mode = ~nonzero
        Vstatic[..., 0][zero_mode] = Vhat[..., 0][zero_mode]
        Vstatic[..., 1][zero_mode] = Vhat[..., 1][zero_mode]
        Vstatic[..., 2][zero_mode] = Vhat[..., 2][zero_mode]

        Vtrans = Vhat - Vstatic
        return Vstatic, Vtrans

    Estatic, Etrans = _project_static_and_transverse(E0hat)
    Bstatic, Btrans = _project_static_and_transverse(B0hat)

    curl_E0_trans = _curl_hat(Etrans, KX, KY, KZ)
    curl_B0_trans = _curl_hat(Btrans, KX, KY, KZ)

    omega = c * kabs
    inv_omega = np.zeros_like(omega)
    inv_omega[nonzero] = 1.0 / omega[nonzero]

    u = np.empty((nt, nx, ny, nz, 6), dtype=float)
    residual = np.empty_like(u)

    for n, tn in enumerate(t):
        tau = tn - t0
        coswt = np.cos(omega * tau)
        sinwt = np.sin(omega * tau)
        s_over_w = sinwt * inv_omega

        Ehat = Estatic + Etrans * coswt[..., None] + (c * curl_B0_trans) * s_over_w[..., None]
        Bhat = Bstatic + Btrans * coswt[..., None] - (c * curl_E0_trans) * s_over_w[..., None]

        Ethat_t = -Etrans * (omega * sinwt)[..., None] + (c * curl_B0_trans) * coswt[..., None]
        Bthat_t = -Btrans * (omega * sinwt)[..., None] - (c * curl_E0_trans) * coswt[..., None]

        curl_Bhat = _curl_hat(Bhat, KX, KY, KZ)
        curl_Ehat = _curl_hat(Ehat, KX, KY, KZ)

        E = _ifft_vec(Ehat)
        B = _ifft_vec(Bhat)

        res_E_hat = Ethat_t - c * curl_Bhat
        res_B_hat = Bthat_t + c * curl_Ehat

        res_E = _ifft_vec(res_E_hat)
        res_B = _ifft_vec(res_B_hat)

        u[n, ..., 0:3] = E
        u[n, ..., 3:6] = B
        residual[n, ..., 0:3] = res_E
        residual[n, ..., 3:6] = res_B

    coords = {
        "t": t,
        "x": x,
        "y": y,
        "z": z,
        "component": np.array(["Ex", "Ey", "Ez", "Bx", "By", "Bz"], dtype=object),
    }

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual,
    }
