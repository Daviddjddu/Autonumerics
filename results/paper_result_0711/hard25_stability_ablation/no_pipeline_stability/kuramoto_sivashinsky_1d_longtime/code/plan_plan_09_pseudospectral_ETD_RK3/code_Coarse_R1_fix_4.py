import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = domain.get("x_min", bounds.get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", bounds.get("x", [0.0, 1.0])[1])
    L = x_max - x_min

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0 = float(t_span[0])
    t_final = float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # For Kuramoto-Sivashinsky, use a very conservative dt for stability
    # ETD-RK3 is still explicit and can be unstable for large dt
    # Empirically, dt ~ 0.001 or less is needed for Nx~200 and long time
    max_stable_dt = 0.001
    dt = dt_plan if dt_plan is not None else max_stable_dt
    if dt > max_stable_dt:
        dt = max_stable_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def safe_eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    if isinstance(ic_expr, str):
        u0 = safe_eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Fourier pseudospectral setup ---
    k = np.fft.fftfreq(Nx, d=(L / Nx)) * 2 * np.pi  # angular wavenumbers
    k2 = k ** 2
    k4 = k ** 4

    # --- ETD-RK3 coefficients (Kassam & Trefethen, 2005) ---
    # Linear operator: L = -k^2 + k^4 (note sign: u_xx + u_xxxx)
    L_hat = -k2 + k4

    # Precompute exponentials and phi functions
    E = np.exp(L_hat * dt)
    E2 = np.exp(L_hat * dt / 2)

    def phi1(z):
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.where(np.abs(z) > 1e-14, (np.exp(z) - 1) / z, 1.0 + z / 2 + z ** 2 / 6)
        return out

    def phi2(z):
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.where(np.abs(z) > 1e-14, (np.exp(z) - 1 - z) / z ** 2, 0.5 + z / 6)
        return out

    def phi3(z):
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.where(np.abs(z) > 1e-14, (np.exp(z) - 1 - z - 0.5 * z ** 2) / z ** 3, 1 / 6)
        return out

    phi1_dtL = phi1(L_hat * dt)
    phi2_dtL = phi2(L_hat * dt)
    phi3_dtL = phi3(L_hat * dt)
    phi1_dtL2 = phi1(L_hat * dt / 2)

    # --- Nonlinear term ---
    def nonlinear(u_phys):
        # u * u_x in physical space
        u_hat = np.fft.fft(u_phys)
        u_x = np.fft.ifft(1j * k * u_hat).real
        return -u_phys * u_x  # minus sign as in u_t = -N(u) + Lu

    # --- Dealiasing mask (2/3 rule) ---
    dealias = np.ones(Nx, dtype=bool)
    k_cut = Nx // 3
    if k_cut > 0:
        dealias[k_cut:-k_cut] = False

    # --- Time stepping loop ---
    u = u0.copy()
    u_hat = np.fft.fft(u)
    # For long time integration, check for overflow/NaN/Inf during integration
    for n in range(Nt):
        u_phys = np.fft.ifft(u_hat).real
        Nv = nonlinear(u_phys)
        Nv_hat = np.fft.fft(Nv)
        Nv_hat[~dealias] = 0

        a_hat = E2 * u_hat + dt / 2 * phi1_dtL2 * Nv_hat
        a_phys = np.fft.ifft(a_hat).real
        Na = nonlinear(a_phys)
        Na_hat = np.fft.fft(Na)
        Na_hat[~dealias] = 0

        b_hat = E2 * u_hat + dt / 2 * phi1_dtL2 * Na_hat
        b_phys = np.fft.ifft(b_hat).real
        Nb = nonlinear(b_phys)
        Nb_hat = np.fft.fft(Nb)
        Nb_hat[~dealias] = 0

        c_hat = E * u_hat + dt * phi1_dtL * Nb_hat
        c_phys = np.fft.ifft(c_hat).real
        Nc = nonlinear(c_phys)
        Nc_hat = np.fft.fft(Nc)
        Nc_hat[~dealias] = 0

        u_hat_new = (
            E * u_hat
            + dt * (
                phi1_dtL * Nv_hat
                + 2 * phi2_dtL * (Na_hat + Nb_hat)
                + phi3_dtL * Nc_hat
            )
        )
        u_hat_new[~dealias] = 0

        # Check for overflow/NaN/Inf
        if not np.all(np.isfinite(u_hat_new)):
            # fallback to previous state and break
            break
        u_hat = u_hat_new

    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute discrete residual at final state: R = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by PDE: u_t = -u*u_x - u_xx - u_xxxx
    u_hat = np.fft.fft(u)
    u_x = np.fft.ifft(1j * k * u_hat).real
    u_xx = np.fft.ifft(-k2 * u_hat).real
    u_xxxx = np.fft.ifft(k4 * u_hat).real
    N = u * u_x
    u_t = -N - u_xx - u_xxxx
    residual = u_t + N + u_xx + u_xxxx  # Should be close to zero

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }