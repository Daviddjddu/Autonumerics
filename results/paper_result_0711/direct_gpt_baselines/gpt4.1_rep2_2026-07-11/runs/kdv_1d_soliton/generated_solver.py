import numpy as np

def solve_pde(pde_spec, plan):
    # Extract domain and parameters
    x_min = pde_spec['domain']['x_min']
    x_max = pde_spec['domain']['x_max']
    t0, t1 = pde_spec['t_span']
    final_time = pde_spec['final_time']
    c = pde_spec['parameters']['c']
    x0 = pde_spec['parameters']['x0']

    # Discretization parameters
    Nx = 512  # number of spatial points (power of 2 for FFT)
    Nt = 2000  # number of time steps
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    dt = (t1 - t0) / Nt
    t = np.linspace(t0, t1, Nt+1)

    # Initial condition
    u0 = 0.5 * (1/np.cosh(0.5*(x-x0)))**2
    u = u0.copy()

    # Precompute wavenumbers for FFT
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ik = 1j * k
    ik3 = (1j * k)**3

    # ETDRK4 coefficients (Cox & Matthews 2002)
    L = -ik3
    E = np.exp(dt*L)
    E2 = np.exp(dt*L/2)
    M = 32  # for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)
    LR = dt * L[:, None] + r
    Q = dt * np.mean((np.exp(LR/2)-1)/LR, axis=1)
    f1 = dt * np.mean((-4 - LR + np.exp(LR)*(4 - 3*LR + LR**2)) / LR**3, axis=1)
    f2 = dt * np.mean((2 + LR + np.exp(LR)*(-2 + LR)) / LR**3, axis=1)
    f3 = dt * np.mean((-4 - 3*LR - LR**2 + np.exp(LR)*(4 - LR)) / LR**3, axis=1)

    # Storage for solution at final time
    u_out = None

    # Time stepping loop (ETDRK4)
    v = np.fft.fft(u)
    for n in range(Nt):
        Nv = -6.0 * np.fft.fft(np.real(np.fft.ifft(v))**2 * 0.5 * ik)
        a = E2 * v + Q * Nv
        Na = -6.0 * np.fft.fft(np.real(np.fft.ifft(a))**2 * 0.5 * ik)
        b = E2 * v + Q * Na
        Nb = -6.0 * np.fft.fft(np.real(np.fft.ifft(b))**2 * 0.5 * ik)
        c_ = E * v + f1 * Nv + f2 * (Na + Nb)
        Nc = -6.0 * np.fft.fft(np.real(np.fft.ifft(c_))**2 * 0.5 * ik)
        v = E * v + f1 * Nv + f2 * (Na + Nb) + f3 * Nc
        if n == Nt-1:
            u_out = np.real(np.fft.ifft(v))

    # Compute residual at final time
    # u_t ≈ (u_out - u0) / (t1 - t0)
    u_x = np.fft.ifft(ik * np.fft.fft(u_out)).real
    u_xxx = np.fft.ifft((ik**3) * np.fft.fft(u_out)).real
    u_t = (u_out - u0) / (t1 - t0)
    residual = u_t + 6 * u_out * u_x + u_xxx

    # Prepare output
    result = {
        'u': u_out,
        'coords': {'x': x, 't': t1},
        'residual': residual
    }
    return result
