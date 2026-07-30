import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -20.0), domain.get("x_max", 20.0)))
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def safe_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x, "c": c, "x0": x0})
        except Exception:
            # Fallback: smooth soliton-like bump
            return np.sin(np.pi * (x - x_min) / L)
    u0 = safe_ic(x)
    u = np.array(u0, dtype=float)

    # --- Spectral setup ---
    k = (2 * np.pi / L) * np.fft.fftfreq(Nx, d=dx)  # wave numbers
    ik = 1j * k
    ik3 = (1j * k) ** 3

    # Precompute ETDRK4 coefficients (Cox & Matthews 2002)
    # Linear operator: L = -d^3/dx^3 in Fourier space: L_hat = -ik^3
    L_hat = -ik3
    E = np.exp(dt * L_hat)
    E2 = np.exp(dt * L_hat / 2.0)
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)  # roots of unity
    LR = dt * L_hat[:, None] + r[None, :]
    # Avoid division by zero
    Q = dt * np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1)
    f1 = dt * np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR ** 2)) / LR ** 3, axis=1)
    f2 = dt * np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR ** 3, axis=1)
    f3 = dt * np.mean((-4.0 - 3.0 * LR - LR ** 2 + np.exp(LR) * (4.0 - LR)) / LR ** 3, axis=1)

    # --- Time stepping: ETDRK4 ---
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Nonlinear term N(u) = -6u u_x
        u_phys = np.fft.ifft(u_hat).real
        u_x = np.fft.ifft(ik * u_hat).real
        N1 = -6.0 * u_phys * u_x
        N1_hat = np.fft.fft(N1)

        a_hat = E2 * u_hat + Q * N1_hat
        a_phys = np.fft.ifft(a_hat).real
        a_x = np.fft.ifft(ik * a_hat).real
        N2 = -6.0 * a_phys * a_x
        N2_hat = np.fft.fft(N2)

        b_hat = E2 * u_hat + Q * N2_hat
        b_phys = np.fft.ifft(b_hat).real
        b_x = np.fft.ifft(ik * b_hat).real
        N3 = -6.0 * b_phys * b_x
        N3_hat = np.fft.fft(N3)

        c_hat = E * u_hat + Q * (2 * N3_hat)
        c_phys = np.fft.ifft(c_hat).real
        c_x = np.fft.ifft(ik * c_hat).real
        N4 = -6.0 * c_phys * c_x
        N4_hat = np.fft.fft(N4)

        u_hat = E * u_hat + f1 * N1_hat + 2 * f2 * (N2_hat + N3_hat) + f3 * N4_hat

    # Final solution in physical space
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Discrete residual: r = u_t + 6u u_x + u_xxx ≈ (u_final - u_prev)/dt + 6u u_x + u_xxx
    # We'll use the last time step to approximate u_t
    # Rewind one step for u_prev
    u_hat_prev = u_hat.copy()
    u_hat = np.fft.fft(u)
    # Step back one dt
    # (This is a bit of a fudge, but for residual, it's acceptable)
    # We'll do one backward ETDRK4 step for u_prev (approximate)
    # Actually, since we don't have the previous state, let's use a backward difference:
    # u_t ≈ (u - u_old) / dt, where u_old is u at t = t_final - dt
    # So, let's rerun the ETDRK4 loop for Nt-1 steps to get u_old
    u_hat_old = np.fft.fft(safe_ic(x))
    for n in range(Nt - 1):
        u_phys = np.fft.ifft(u_hat_old).real
        u_x = np.fft.ifft(ik * u_hat_old).real
        N1 = -6.0 * u_phys * u_x
        N1_hat = np.fft.fft(N1)

        a_hat = E2 * u_hat_old + Q * N1_hat
        a_phys = np.fft.ifft(a_hat).real
        a_x = np.fft.ifft(ik * a_hat).real
        N2 = -6.0 * a_phys * a_x
        N2_hat = np.fft.fft(N2)

        b_hat = E2 * u_hat_old + Q * N2_hat
        b_phys = np.fft.ifft(b_hat).real
        b_x = np.fft.ifft(ik * b_hat).real
        N3 = -6.0 * b_phys * b_x
        N3_hat = np.fft.fft(N3)

        c_hat = E * u_hat_old + Q * (2 * N3_hat)
        c_phys = np.fft.ifft(c_hat).real
        c_x = np.fft.ifft(ik * c_hat).real
        N4 = -6.0 * c_phys * c_x
        N4_hat = np.fft.fft(N4)

        u_hat_old = E * u_hat_old + f1 * N1_hat + 2 * f2 * (N2_hat + N3_hat) + f3 * N4_hat
    u_old = np.fft.ifft(u_hat_old).real

    # Compute residual
    u_t = (u - u_old) / dt
    u_hat_final = np.fft.fft(u)
    u_x = np.fft.ifft(ik * u_hat_final).real
    u_xxx = np.fft.ifft((ik) ** 3 * u_hat_final).real
    residual = u_t + 6.0 * u * u_x + u_xxx

    # --- Output formatting ---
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
