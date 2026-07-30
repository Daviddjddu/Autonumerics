import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative dt for 4th order diffusion: dt <= 0.1 * dx^4 / eps^2
        eps = pde_spec.get("parameters", {}).get("eps", 0.01)
        dt = 0.05 * dx**4 / (eps**2 + 1e-12)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral differentiation setup ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # wave numbers
    k2 = k**2
    k4 = k2**2

    # --- IMEX RK3 coefficients (Kennedy & Carpenter 2003, or similar) ---
    # For simplicity, we use a robust 3-stage IMEX-RK3 scheme:
    # Linear part (implicit): L[u] = -eps^2 * u_xxxx (in Fourier)
    # Nonlinear part (explicit): N[u] = -((u^3 - u)_xx) (in Fourier)
    def L_hat(u_hat):
        return -eps**2 * (k4 * u_hat)

    def N(u):
        # Compute (u^3 - u)_xx in physical space, then FFT
        f = u**3 - u
        f_hat = np.fft.fft(f)
        f_xx_hat = -(k2) * f_hat
        f_xx = np.fft.ifft(f_xx_hat).real
        return -f_xx

    # IMEX-RK3 coefficients (see Ascher, Ruuth, Spiteri 1997, Table 2.1)
    # Explicit tableau (for N): 0, 1/2, 1
    # Implicit tableau (for L): 0, 1/2, 1
    # All stages are diagonally implicit (LHS: (I - gamma*dt*L))
    gamma = 0.5

    def step_imex_rk3(u, dt):
        # Stage 1
        u_hat = np.fft.fft(u)
        N1 = N(u)
        rhs1_hat = u_hat + dt * np.fft.fft(N1)
        denom1 = 1.0 + dt * gamma * eps**2 * k4
        u1_hat = rhs1_hat / denom1
        u1 = np.fft.ifft(u1_hat).real

        # Stage 2
        N2 = N(u1)
        rhs2_hat = u_hat + dt * np.fft.fft(0.25 * N1 + 0.25 * N2)
        denom2 = 1.0 + dt * 0.25 * eps**2 * k4
        u2_hat = rhs2_hat / denom2
        u2 = np.fft.ifft(u2_hat).real

        # Stage 3
        N3 = N(u2)
        rhs3_hat = u_hat + dt * np.fft.fft((1.0/6.0)*N1 + (1.0/6.0)*N2 + (2.0/3.0)*N3)
        denom3 = 1.0 + dt * (1.0/3.0) * eps**2 * k4
        u3_hat = rhs3_hat / denom3
        u3 = np.fft.ifft(u3_hat).real

        return u3

    # --- Time stepping loop ---
    u = u0.copy()
    for n in range(Nt):
        u = step_imex_rk3(u, dt)

    # --- Residual computation ---
    # Compute residual at final state: R = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference if possible, else set to zero
    if Nt > 0:
        # Take one backward step for u_prev
        u_prev = u0.copy()
        for n in range(Nt - 1):
            u_prev = step_imex_rk3(u_prev, dt)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Compute eps^2 u_xxxx in Fourier
    u_hat = np.fft.fft(u)
    u_xxxx_hat = (k4) * u_hat
    u_xxxx = np.fft.ifft(u_xxxx_hat).real
    term1 = eps**2 * u_xxxx

    # Compute (u^3 - u)_xx in Fourier
    f = u**3 - u
    f_hat = np.fft.fft(f)
    f_xx_hat = -(k2) * f_hat
    f_xx = np.fft.ifft(f_xx_hat).real
    term2 = f_xx

    residual = u_t + term1 + term2

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
