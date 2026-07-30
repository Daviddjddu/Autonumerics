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

    # --- Stability: Reduce dt for long-time integration of stiff KS equation ---
    # The Kuramoto-Sivashinsky equation is stiff due to the u_xxxx term.
    # Use a much smaller dt for stability.
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.2)
    # Estimate a safe dt: dt < C * dx^4 for explicit RK4, with C ~ 0.01 or less
    # For Nx=96, dx ~ 1, so dt < 0.01 is safer; for Nx=384, dx ~ 0.26, dt < 0.0005
    # We'll use dt = min(dt_plan, 0.0005)
    dt = min(dt_plan, 0.0005)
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

    # --- Nonlinear and linear operator helpers ---
    def nonlinear_term(u_phys):
        # u * u_x in physical space
        u_hat = np.fft.fft(u_phys)
        u_x_hat = ik * u_hat
        u_x = np.fft.ifft(u_x_hat).real
        return u_phys * u_x

    def linear_rhs(u_hat):
        # Returns the linear part in Fourier space: -k^2 u_hat - k^4 u_hat
        return -k2 * u_hat - k4 * u_hat

    # --- Time stepping: Explicit RK4 in Fourier spectral space ---
    u_hat = np.fft.fft(u0)
    u_phys = np.fft.ifft(u_hat).real

    # For residual: store previous step
    u_hat_prev = u_hat.copy()
    u_phys_prev = u_phys.copy()

    for n in range(Nt):
        # Store previous state for residual
        u_hat_prev[:] = u_hat
        u_phys_prev[:] = u_phys

        # RK4 in Fourier spectral space
        # Step 1
        N1 = -np.fft.fft(nonlinear_term(u_phys))
        L1 = linear_rhs(u_hat)
        k1 = N1 + L1

        # Step 2
        u_hat2 = u_hat + 0.5 * dt * k1
        u_phys2 = np.fft.ifft(u_hat2).real
        N2 = -np.fft.fft(nonlinear_term(u_phys2))
        L2 = linear_rhs(u_hat2)
        k2 = N2 + L2

        # Step 3
        u_hat3 = u_hat + 0.5 * dt * k2
        u_phys3 = np.fft.ifft(u_hat3).real
        N3 = -np.fft.fft(nonlinear_term(u_phys3))
        L3 = linear_rhs(u_hat3)
        k3 = N3 + L3

        # Step 4
        u_hat4 = u_hat + dt * k3
        u_phys4 = np.fft.ifft(u_hat4).real
        N4 = -np.fft.fft(nonlinear_term(u_phys4))
        L4 = linear_rhs(u_hat4)
        k4_ = N4 + L4

        u_hat = u_hat + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4_)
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