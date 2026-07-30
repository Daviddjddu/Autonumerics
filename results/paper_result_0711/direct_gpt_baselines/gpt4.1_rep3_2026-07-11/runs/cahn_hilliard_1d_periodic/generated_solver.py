import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    eps = pde_spec["parameters"]["eps"]
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    t0, tf = pde_spec["t_span"]
    L = x_max - x_min

    # Discretization parameters
    Nx = 128  # spatial points (fine enough for 4th derivatives)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid

    dt = 1e-5  # time step (small for stability)
    Nt = int(np.ceil((tf - t0) / dt))
    dt = (tf - t0) / Nt  # adjust so t[-1] == tf
    t = np.linspace(t0, tf, Nt + 1)

    # Initial condition
    u = 0.1 * np.cos(2 * np.pi * x)
    u_hist = np.zeros((Nt + 1, Nx))
    u_hist[0] = u.copy()

    # Precompute spectral wave numbers for periodic BCs
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    k2 = k ** 2
    k4 = k2 ** 2

    # Time stepping: semi-implicit Fourier spectral (ETDRK2)
    # Linear part: L[u] = -eps^2 u_xxxx
    # Nonlinear part: N[u] = -((u^3 - u)_xx)
    L_op = -eps ** 2 * k4
    E = np.exp(L_op * dt)
    E2 = np.exp(L_op * dt / 2)
    # ETDRK2 coefficients
    L_op[L_op == 0] = 1e-20  # avoid division by zero
    Q = (E2 - 1) / L_op
    f = lambda u: -np.fft.ifft(k2 * np.fft.fft(u ** 3 - u)).real

    for n in range(Nt):
        u_hat = np.fft.fft(u)
        Nu = f(u)
        a = np.fft.ifft(E2 * u_hat + Q * np.fft.fft(Nu)).real
        Na = f(a)
        u_hat_new = E * u_hat + Q * np.fft.fft(Na)
        u = np.fft.ifft(u_hat_new).real
        u_hist[n + 1] = u

    # Compute residual at final time
    # residual = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference
    u_final = u_hist[-1]
    u_prev = u_hist[-2]
    u_t_num = (u_final - u_prev) / dt
    u_hat_final = np.fft.fft(u_final)
    u_xxxx = np.fft.ifft(k4 * u_hat_final).real
    nonlinear = u_final ** 3 - u_final
    nonlinear_xx = np.fft.ifft(k2 * np.fft.fft(nonlinear)).real
    residual = u_t_num + eps ** 2 * u_xxxx + nonlinear_xx

    result = {
        "u": u_hist[-1],
        "coords": {"x": x, "t": t[-1]},
        "residual": residual
    }
    return result
