import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    x_min = pde_spec["domain"]["x_min"]
    x_max = pde_spec["domain"]["x_max"]
    t0, t1 = pde_spec["t_span"]
    m = pde_spec["parameters"]["m"]
    L = x_max - x_min

    # Numerical parameters
    Nx = 128  # spatial grid points (sufficient for smooth plane wave)
    Nt = 200  # time steps
    dx = (x_max - x_min) / Nx
    dt = (t1 - t0) / Nt

    # Grids
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    t = np.linspace(t0, t1, Nt+1)

    # Initial condition
    u0 = np.exp(1j * m * x)

    # Precompute FFT wave numbers for periodic BCs
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    k2 = k**2

    # Crank-Nicolson coefficients for i u_t = -0.5 u_xx
    # u^{n+1} - u^n = dt * (i/2) * 0.5 * (u_xx^{n+1} + u_xx^n)
    # In Fourier: u_hat^{n+1} - u_hat^n = dt * (i/2) * 0.5 * ( -k^2 u_hat^{n+1} - k^2 u_hat^n )
    # Rearranged:
    # (1 + 0.25j*dt*k^2) u_hat^{n+1} = (1 - 0.25j*dt*k^2) u_hat^n

    A = 1 + 0.25j * dt * k2
    B = 1 - 0.25j * dt * k2

    # Storage
    u = np.zeros((Nt+1, Nx), dtype=np.complex128)
    u[0] = u0

    # Time stepping
    u_hat = np.fft.fft(u0)
    for n in range(Nt):
        rhs = B * u_hat
        u_hat = rhs / A
        u[n+1] = np.fft.ifft(u_hat)

    # Residual computation at each time step (pointwise)
    # Residual: R = 1j * u_t + 0.5 * u_xx
    residual = np.zeros_like(u, dtype=np.complex128)
    for n in range(1, Nt+1):
        u_t = (u[n] - u[n-1]) / dt
        u_xx = np.fft.ifft(-k2 * np.fft.fft(u[n]))
        residual[n] = 1j * u_t + 0.5 * u_xx
    # For n=0, use forward difference
    u_t0 = (u[1] - u[0]) / dt
    u_xx0 = np.fft.ifft(-k2 * np.fft.fft(u[0]))
    residual[0] = 1j * u_t0 + 0.5 * u_xx0

    # Output
    result = {
        "u": u,
        "coords": {"x": x, "t": t},
        "residual": residual
    }
    return result
