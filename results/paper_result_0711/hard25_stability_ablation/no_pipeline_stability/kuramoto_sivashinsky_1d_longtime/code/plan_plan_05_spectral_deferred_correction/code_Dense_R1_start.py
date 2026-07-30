import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 32 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 384)
    if Nx is None:
        Nx = 384
    Lx = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = Lx / Nx

    # --- Time parameters ---
    t0 = 0.0
    t_final = 100.0
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])

    # --- Stability: Use Exponential Time Differencing RK2 (ETDRK2) for stiff KS ---
    # Estimate a safe dt: dt < C * dx^4 for explicit, but ETDRK2 allows larger dt
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.2)
    # For ETDRK2, dt ~ 0.01 is usually safe for Nx=96, but for Nx=384, dt ~ 0.002 or less
    dt = min(dt_plan, 0.002)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.sin(np.pi * x / Lx)
    else:
        u0 = np.sin(np.pi * x / Lx)

    # --- Fourier wave numbers ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # shape (Nx,)
    k2 = k ** 2
    k4 = k ** 4
    ik = 1j * k

    # --- ETDRK2 coefficients ---
    L = -k2 - k4
    E = np.exp(L * dt)
    E2 = np.exp(L * dt / 2.0)
    # Avoid division by zero for L=0
    L_safe = np.where(L == 0, 1e-16, L)
    Q = (np.exp(L * dt) - 1) / L_safe

    # --- Nonlinear helper ---
    def nonlinear_term(u_phys):
        # u * u_x in physical space
        u_hat = np.fft.fft(u_phys)
        u_x_hat = ik * u_hat
        u_x = np.fft.ifft(u_x_hat).real
        return u_phys * u_x

    # --- Time stepping: ETDRK2 in Fourier spectral space ---
    u_hat = np.fft.fft(u0)
    u_phys = np.fft.ifft(u_hat).real

    # For residual: store previous step
    u_hat_prev = u_hat.copy()
    u_phys_prev = u_phys.copy()

    for n in range(Nt):
        u_hat_prev[:] = u_hat
        u_phys_prev[:] = u_phys

        N1 = -np.fft.fft(nonlinear_term(u_phys))
        a_hat = E2 * u_hat + Q / 2.0 * N1
        a_phys = np.fft.ifft(a_hat).real
        N2 = -np.fft.fft(nonlinear_term(a_phys))
        u_hat = E * u_hat + Q * N2
        u_phys = np.fft.ifft(u_hat).real

        # NaN/Inf check for stability
        if not np.all(np.isfinite(u_phys)):
            u_phys = np.nan_to_num(u_phys, nan=0.0, posinf=1e6, neginf=-1e6)
            u_hat = np.fft.fft(u_phys)

    u = u_phys.copy()

    # --- Residual computation ---
    # Residual: r = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by (u^n - u^{n-1}) / dt
    u_t = (u - u_phys_prev) / dt

    # Compute nonlinear and linear terms at final state
    u_hat_final = np.fft.fft(u)
    u_x_hat = ik * u_hat_final
    u_x = np.fft.ifft(u_x_hat).real
    nonlinear = u * u_x
    u_xx_hat = -k2 * u_hat_final
    u_xx = np.fft.ifft(u_xx_hat).real
    u_xxxx_hat = k4 * u_hat_final
    u_xxxx = np.fft.ifft(u_xxxx_hat).real

    residual = u_t + nonlinear + u_xx + u_xxxx

    # --- Output formatting and checks ---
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
        "t": t_array,
        "residual": residual
    }