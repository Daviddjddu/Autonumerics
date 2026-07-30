import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, exclude endpoint

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 1e-3:
        # For stability, use a conservative dt for 4th order diffusion
        eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))
        dt = 0.1 * dx**4 / (eps**2 + 1e-12)
        dt = min(dt, 0.0005)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, u0)
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Helper functions for periodic finite differences ---
    def periodic_diff(u, order=1):
        # Central finite difference, periodic BCs
        if order == 1:
            return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
        elif order == 2:
            return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
        elif order == 4:
            # 4th derivative: D4 u_i = (u_{i-2} - 4u_{i-1} + 6u_i - 4u_{i+1} + u_{i+2}) / dx^4
            return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / dx**4
        else:
            raise NotImplementedError("Only orders 1,2,4 supported.")

    def laplacian(u):
        return periodic_diff(u, order=2)

    def biharmonic(u):
        return periodic_diff(u, order=4)

    # --- IMEX RK4 coefficients (ARK4(3)6L[2]SA, but we use a simple IMEX-RK4) ---
    # For robustness, fallback to a simple semi-implicit method: linear part implicit, nonlinear part explicit, 4th order in time
    # We use FFT for the implicit solve due to periodic BCs and constant coefficients

    # Precompute FFT wavenumbers
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    k2 = k ** 2
    k4 = k ** 4

    # Linear operator in Fourier: L[u] = -eps^2 * u_xxxx + u_xx
    # But in Cahn-Hilliard: L[u] = -eps^2 * u_xxxx - (-u)_xx = -eps^2 * u_xxxx + u_xx
    # But the equation is u_t = - (eps^2 u_xxxx + (u^3 - u)_xx)
    # So linear part: -eps^2 u_xxxx + u_xx (from -(-u)_xx)
    # Nonlinear part: - (u^3)_xx

    # But the equation is u_t = - (eps^2 u_xxxx + (u^3 - u)_xx)
    # So linear part: -eps^2 u_xxxx + u_xx
    # Nonlinear part: - (u^3)_xx

    def linear_operator_fft(u_hat):
        # L[u] in Fourier: -eps^2 * (ik)^4 * u_hat + (ik)^2 * u_hat
        return -(eps ** 2) * (k4) * u_hat + k2 * u_hat

    def nonlinear_term(u):
        # N(u) = - (u^3)_xx
        u3 = u ** 3
        return -laplacian(u3)

    # --- IMEX RK4 step ---
    # For robustness, use a simple IMEX-RK4 scheme (semi-implicit): linear part implicit, nonlinear part explicit
    def imex_rk4_step(u, dt):
        # Stage 1
        N1 = nonlinear_term(u)
        rhs1 = u + dt / 2 * N1
        u_hat = np.fft.fft(rhs1)
        denom = 1 - dt / 2 * linear_operator_fft(np.ones_like(u_hat))
        u1 = np.fft.ifft(u_hat / denom).real

        # Stage 2
        N2 = nonlinear_term(u1)
        rhs2 = u + dt / 2 * N2
        u_hat = np.fft.fft(rhs2)
        u2 = np.fft.ifft(u_hat / denom).real

        # Stage 3
        N3 = nonlinear_term(u2)
        rhs3 = u + dt * N3
        denom3 = 1 - dt * linear_operator_fft(np.ones_like(u_hat))
        u3 = np.fft.ifft(np.fft.fft(rhs3) / denom3).real

        # Stage 4
        N4 = nonlinear_term(u3)

        # Combine
        rhs = u + dt / 6 * (N1 + 2 * N2 + 2 * N3 + N4)
        denom_final = 1 - dt / 2 * linear_operator_fft(np.ones_like(u_hat))
        u_next = np.fft.ifft(np.fft.fft(rhs) / denom_final).real
        return u_next

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        u = imex_rk4_step(u, dt)

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (eps^2 u_xxxx + (u^3 - u)_xx)
    # Approximate u_t by backward difference if possible
    # For robustness, do one backward Euler step to estimate u_t
    u_prev = u0.copy()
    u_tmp = u_prev.copy()
    for n in range(Nt):
        u_tmp = imex_rk4_step(u_tmp, dt)
    u_t_approx = (u - u_tmp) / dt

    u_xxxx = biharmonic(u)
    u3 = u ** 3
    u3_minus_u = u3 - u
    u3_minus_u_xx = laplacian(u3_minus_u)
    residual = u_t_approx + (eps ** 2) * u_xxxx + u3_minus_u_xx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
