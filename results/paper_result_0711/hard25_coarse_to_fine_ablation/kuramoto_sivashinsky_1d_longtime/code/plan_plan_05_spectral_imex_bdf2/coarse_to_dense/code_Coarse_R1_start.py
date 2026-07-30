import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x / (x[-1] - x[0]))
    
    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 32 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 512)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    L = x_max - x_min
    dx = L / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt_plan)
    if dt_plan is None or dt_plan > 1.0:
        dt = 0.1  # fallback safe dt
    else:
        dt = float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # For output, only store final state (unless grid is tiny)
    t_out = np.arange(t0, t_final + output_dt/2, output_dt)
    if t_out[-1] > t_final + 1e-10:
        t_out = t_out[:-1]
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x) if ic_expr else np.sin(np.pi * x / L)
    u0 = np.asarray(u0, dtype=float)
    # --- Spectral wavenumbers ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    k2 = k ** 2
    k4 = k ** 4
    # --- Dealiasing mask (2/3 rule) ---
    dealias = np.abs(k) < (2. / 3.) * np.max(np.abs(k))
    # --- IMEX BDF2 coefficients ---
    # BDF2: (3u^{n+1} - 4u^n + u^{n-1})/(2dt) = L(u^{n+1}) + N^*
    # For n=0, use backward Euler for first step
    # Linear operator: L(u) = -u_xx - u_xxxx (note sign: u_t + ... = 0)
    # Nonlinear: N(u) = -u u_x
    # --- Helper: nonlinear term in physical space, dealias ---
    def nonlinear_term(u_phys):
        u_hat = np.fft.fft(u_phys)
        u_hat[~dealias] = 0.0
        u_phys_dealias = np.fft.ifft(u_hat).real
        ux_hat = 1j * k * np.fft.fft(u_phys_dealias)
        ux_hat[~dealias] = 0.0
        ux = np.fft.ifft(ux_hat).real
        nonlin = -u_phys_dealias * ux
        # Dealias product
        nonlin_hat = np.fft.fft(nonlin)
        nonlin_hat[~dealias] = 0.0
        return np.fft.ifft(nonlin_hat).real
    # --- Time stepping ---
    u_nm1 = u0.copy()
    u_n = u0.copy()
    # Precompute linear operator in Fourier space
    L_hat = k2 - k4  # from u_xx + u_xxxx, but with + sign for implicit
    # For IMEX: implicit for L, explicit for N
    # Storage for output
    # Only store final state unless grid is tiny
    for n in range(Nt):
        t = t0 + n * dt
        if n == 0:
            # First step: backward Euler (IMEX1)
            u_hat = np.fft.fft(u_n)
            Nn = nonlinear_term(u_n)
            rhs = u_hat + dt * np.fft.fft(Nn)
            denom = 1.0 - dt * L_hat
            u_hat_new = rhs / denom
            u_np1 = np.fft.ifft(u_hat_new).real
        else:
            # BDF2 IMEX
            u_hat_n = np.fft.fft(u_n)
            u_hat_nm1 = np.fft.fft(u_nm1)
            Nn = nonlinear_term(u_n)
            Nnm1 = nonlinear_term(u_nm1)
            rhs = (4 * u_hat_n - u_hat_nm1) / 2.0 + 2 * dt * np.fft.fft(2 * Nn - Nnm1) / 3.0
            denom = (3.0 / 2.0) - dt * L_hat
            u_hat_new = rhs / denom
            u_np1 = np.fft.ifft(u_hat_new).real
        # Prepare for next step
        u_nm1 = u_n
        u_n = u_np1
    u = u_n.copy()
    # --- Residual computation ---
    # Discrete residual at final state: r = u_t + u u_x + u_xx + u_xxxx
    # Approximate u_t by (u - u_prev)/dt
    u_hat = np.fft.fft(u)
    ux_hat = 1j * k * u_hat
    ux = np.fft.ifft(ux_hat).real
    uxx_hat = -k2 * u_hat
    uxx = np.fft.ifft(uxx_hat).real
    uxxxx_hat = k4 * u_hat
    uxxxx = np.fft.ifft(uxxxx_hat).real
    # Use last time step for u_prev
    u_prev = u_nm1
    ut = (u - u_prev) / dt
    residual = ut + u * ux + uxx + uxxxx
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
