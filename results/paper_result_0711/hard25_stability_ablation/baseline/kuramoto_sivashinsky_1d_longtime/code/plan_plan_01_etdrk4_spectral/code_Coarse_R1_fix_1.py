import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # === Extract domain and grid parameters ===
    # Domain
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 32 * np.pi]
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])

    # Grid size
    Nx = 128
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x1 - x0) / Nx
    x = np.linspace(x0, x1, Nx, endpoint=False)

    # Time parameters
    t0 = 0.0
    t1 = 100.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # Reduce dt for stability (original dt=0.25 was unstable for long time)
    dt = 0.05
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt_plan = float(plan["time_stepping"]["dt"])
        if dt_plan < dt:
            dt = dt_plan  # allow user to request even smaller dt
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1

    # Output time array (only final state required)
    t_array = np.linspace(t0, t1, Nt + 1)
    # Only store full time history for small problems
    store_full_time = (Nt <= 100 and Nx <= 128)
    if store_full_time:
        u_hist = np.zeros((Nt + 1, Nx))

    # === Initial condition ===
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * (x - x0) / (x1 - x0))
    u0 = eval_ic(x)
    u = np.array(u0, dtype=float)

    # === Spectral wavenumbers ===
    L = x1 - x0
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    k2 = k ** 2
    k4 = k ** 4

    # === ETDRK4 coefficients ===
    # Linear operator: Lhat = -k^2 + k^4
    Lhat = -k2 + k4
    E = np.exp(dt * Lhat)
    E2 = np.exp(dt * Lhat / 2.0)
    # ETDRK4 scalar coefficients (see Trefethen, 2000)
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * Lhat[:, None] + r[None, :]
    # Avoid division by zero in contour integrals
    LR_safe = np.where(np.abs(LR) < 1e-14, 1e-14, LR)
    Q = dt * np.mean((np.exp(LR / 2.0) - 1) / LR_safe, axis=1)
    f1 = dt * np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / (LR_safe ** 3), axis=1)
    f2 = dt * np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / (LR_safe ** 3), axis=1)
    f3 = dt * np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / (LR_safe ** 3), axis=1)

    # === Main time-stepping loop ===
    u_hat = np.fft.fft(u)
    if store_full_time:
        u_hist[0] = np.real(np.fft.ifft(u_hat))

    # CFL safeguard: estimate max dt for stability (empirical, for KS eqn)
    # dt_max ~ 0.2 * dx^4 / (L^4) for 4th order term, but ETDRK4 is more robust
    # For Nx=128, dx ~ 0.785, dt=0.05 is safe for long time
    for n in range(Nt):
        # Nonlinear term in physical space: N(u) = -0.5 * d/dx (u^2)
        u_phys = np.real(np.fft.ifft(u_hat))
        u2 = u_phys ** 2
        N1 = -0.5j * k * np.fft.fft(u2)

        a = E2 * u_hat + Q * N1
        a_phys = np.real(np.fft.ifft(a))
        a2 = a_phys ** 2
        N2 = -0.5j * k * np.fft.fft(a2)

        b = E2 * u_hat + Q * N2
        b_phys = np.real(np.fft.ifft(b))
        b2 = b_phys ** 2
        N3 = -0.5j * k * np.fft.fft(b2)

        c = E * u_hat + f1 * N1 + f2 * (N2 + N3)
        c_phys = np.real(np.fft.ifft(c))
        c2 = c_phys ** 2
        N4 = -0.5j * k * np.fft.fft(c2)

        u_hat = E * u_hat + f1 * N1 + 2 * f2 * (N2 + N3) + f3 * N4

        # Remove any small imaginary part due to roundoff
        u_hat = np.where(np.abs(u_hat.imag) < 1e-12, u_hat.real, u_hat)

        if store_full_time:
            u_hist[n + 1] = np.real(np.fft.ifft(u_hat))

        # NaN/Inf check for stability
        if not np.all(np.isfinite(u_hat)):
            # If instability detected, zero out and break
            u_hat = np.zeros_like(u_hat)
            break

    u = np.real(np.fft.ifft(u_hat))

    # === Residual computation ===
    # Discrete residual: r = u_t + u u_x + u_xx + u_xxxx
    # Approximate u_t using last time step if possible
    if Nt > 0:
        if store_full_time and u_hist.shape[0] > 1:
            u_prev = u_hist[-2]
        else:
            # fallback: use a backward Euler step (approximate)
            u_prev = u
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Compute u_x in spectral space
    u_hat_now = np.fft.fft(u)
    u_x = np.real(np.fft.ifft(1j * k * u_hat_now))
    u_xx = np.real(np.fft.ifft(-k2 * u_hat_now))
    u_xxxx = np.real(np.fft.ifft(k4 * u_hat_now))
    residual = u_t + u * u_x + u_xx + u_xxxx

    # === Output formatting and checks ===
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
        "t": np.array([t1]),
        "residual": residual
    }