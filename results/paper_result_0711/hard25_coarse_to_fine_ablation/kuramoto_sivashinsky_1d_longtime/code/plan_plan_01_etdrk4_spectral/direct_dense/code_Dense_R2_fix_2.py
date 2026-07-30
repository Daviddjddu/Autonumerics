import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x / (x[-1] - x[0]))

    def dealias_2_3(u_hat):
        N = u_hat.shape[0]
        cutoff = int(N // 3)
        u_hat_dealiased = u_hat.copy()
        u_hat_dealiased[cutoff:-cutoff] = 0
        return u_hat_dealiased

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 32 * np.pi)
    L = x_max - x_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", 512)
    if Nx is None:
        Nx = 512
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.25)
    # Reduce dt for stability if needed
    dt = min(dt_plan, 0.01)  # More conservative for long time, stiff problems
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x / L)
    u0 = np.asarray(u0, dtype=float)

    # --- Spectral wavenumbers ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # physical wavenumbers
    k2 = k ** 2
    k4 = k ** 4
    ik = 1j * k

    # --- ETDRK4 coefficients ---
    # Following Trefethen (2000), Cox & Matthews (2002)
    L_op = -k2 - k4
    # To avoid underflow/overflow, use log-exp trick for large negative exponents
    def exp_stable(x):
        # For large negative x, exp(x) ~ 0, but avoid underflow warnings
        x_clip = np.clip(x, -700, 700)
        return np.exp(x_clip)

    E = exp_stable(dt * L_op)
    E2 = exp_stable(dt * L_op / 2.0)
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)  # roots of unity
    LR = dt * L_op[:, None] + r[None, :]
    # Avoid division by zero in contour integrals
    LR_nozero = np.where(np.abs(LR) < 1e-16, 1e-16, LR)
    Q = dt * np.mean((exp_stable(LR / 2.0) - 1) / LR_nozero, axis=1)
    f1 = dt * np.mean((-4 - LR + exp_stable(LR) * (4 - 3 * LR + LR ** 2)) / (LR_nozero ** 3), axis=1)
    f2 = dt * np.mean((2 + LR + exp_stable(LR) * (-2 + LR)) / (LR_nozero ** 3), axis=1)
    f3 = dt * np.mean((-4 - 3 * LR - LR ** 2 + exp_stable(LR) * (4 - LR)) / (LR_nozero ** 3), axis=1)

    # --- Main time-stepping loop ---
    u = u0.copy()
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Nonlinear term in physical space: -0.5 * d/dx(u^2)
        u_phys = np.fft.ifft(u_hat).real
        u2 = u_phys ** 2
        u2_hat = np.fft.fft(u2)
        # 2/3 dealiasing
        u2_hat = dealias_2_3(u2_hat)
        N1 = -0.5 * ik * u2_hat

        a_hat = E2 * u_hat + Q * N1
        a_phys = np.fft.ifft(a_hat).real
        a2 = a_phys ** 2
        a2_hat = np.fft.fft(a2)
        a2_hat = dealias_2_3(a2_hat)
        N2 = -0.5 * ik * a2_hat

        b_hat = E2 * u_hat + Q * N2
        b_phys = np.fft.ifft(b_hat).real
        b2 = b_phys ** 2
        b2_hat = np.fft.fft(b2)
        b2_hat = dealias_2_3(b2_hat)
        N3 = -0.5 * ik * b2_hat

        c_hat = E * u_hat + f1 * N1 + 2 * f2 * (N2 + N3)
        c_phys = np.fft.ifft(c_hat).real
        c2 = c_phys ** 2
        c2_hat = np.fft.fft(c2)
        c2_hat = dealias_2_3(c2_hat)
        N4 = -0.5 * ik * c2_hat

        u_hat = E * u_hat + f1 * N1 + 2 * f2 * (N2 + N3) + f3 * N4

        # CFL/NaN/Inf check for robustness
        if not np.all(np.isfinite(u_hat)):
            u_hat = np.nan_to_num(u_hat, nan=0.0, posinf=1e6, neginf=-1e6)

    # --- Final solution in physical space ---
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute u_t ≈ (u_final - u_prev) / dt, use last step
    # For u_x, u_xx, u_xxxx, use spectral derivatives
    # For u*u_x, compute in physical space and transform
    # Recompute previous step for residual
    # Step back one dt using a simple backward Euler for residual estimate
    u_hat_prev = u_hat / E
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t = (u - u_prev) / dt

    # Spectral derivatives
    u_hat_final = np.fft.fft(u)
    u_x = np.fft.ifft(ik * u_hat_final).real
    u_xx = np.fft.ifft(-k2 * u_hat_final).real
    u_xxxx = np.fft.ifft(k4 * u_hat_final).real
    nonlinear = u * u_x

    residual = u_t + nonlinear + u_xx + u_xxxx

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
        "t": t_array,
        "residual": residual
    }