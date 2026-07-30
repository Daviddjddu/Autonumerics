import numpy as np

def solve_pde(pde_spec, plan):
    # Extract domain and parameters
    Lx = pde_spec['domain']['x_max'] - pde_spec['domain']['x_min']
    Ly = pde_spec['domain']['y_max'] - pde_spec['domain']['y_min']
    nu = pde_spec['parameters']['nu']
    t0, t1 = pde_spec['t_span']
    final_time = pde_spec['final_time']

    # Grid parameters (choose moderate resolution for stability)
    Nx = 64
    Ny = 64
    Nt = 400
    dx = Lx / Nx
    dy = Ly / Ny
    dt = (t1 - t0) / Nt

    x = np.linspace(0, Lx, Nx, endpoint=False)
    y = np.linspace(0, Ly, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    u = np.sin(X) * np.cos(Y)
    v = -np.cos(X) * np.sin(Y)

    # Precompute wavenumbers for FFT
    kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
    kx2 = kx**2
    ky2 = ky**2
    kx = kx[:, None]
    ky = ky[None, :]
    k2 = kx**2 + ky**2
    k2[0,0] = 1.0  # avoid division by zero for pressure solve

    # Storage for solution
    u_hist = np.zeros((Nt+1, Nx, Ny))
    v_hist = np.zeros((Nt+1, Nx, Ny))
    u_hist[0] = u
    v_hist[0] = v
    t_hist = np.linspace(t0, t1, Nt+1)

    for n in range(Nt):
        # Nonlinear terms (compute in physical space)
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)

        # Compute derivatives in spectral space
        ux = np.fft.ifft2(1j * kx * u_hat).real
        uy = np.fft.ifft2(1j * ky * u_hat).real
        vx = np.fft.ifft2(1j * kx * v_hat).real
        vy = np.fft.ifft2(1j * ky * v_hat).real

        # Nonlinear advection
        nonlinear_u = u * ux + v * uy
        nonlinear_v = u * vx + v * vy

        # Forward Euler for nonlinear, Crank-Nicolson for diffusion
        # Step 1: explicit nonlinear + implicit diffusion (CN)
        u_rhs = u - dt * nonlinear_u
        v_rhs = v - dt * nonlinear_v

        u_rhs_hat = np.fft.fft2(u_rhs)
        v_rhs_hat = np.fft.fft2(v_rhs)

        # Crank-Nicolson for diffusion: (I - 0.5*dt*nu*L) u^{n+1} = (I + 0.5*dt*nu*L) u^*
        factor = 1.0 + 0.5 * dt * nu * k2
        u_star_hat = (u_rhs_hat + 0.5 * dt * nu * k2 * u_hat) / factor
        v_star_hat = (v_rhs_hat + 0.5 * dt * nu * k2 * v_hat) / factor

        # Step 2: projection to enforce incompressibility
        div_hat = 1j * kx * u_star_hat + 1j * ky * v_star_hat
        p_hat = div_hat / k2
        p_hat[0,0] = 0.0  # mean pressure is arbitrary

        u_hat_new = u_star_hat - 1j * kx * p_hat
        v_hat_new = v_star_hat - 1j * ky * p_hat

        # Transform back to physical space
        u = np.fft.ifft2(u_hat_new).real
        v = np.fft.ifft2(v_hat_new).real

        u_hist[n+1] = u
        v_hist[n+1] = v

    # Final solution
    u_final = np.stack([u, v], axis=0)  # shape (2, Nx, Ny)
    coords = {'x': x, 'y': y, 't': t_hist}

    # Compute residual at final time
    # u_t ≈ (u^n - u^{n-1})/dt
    u_t = (u_hist[-1] - u_hist[-2]) / dt
    v_t = (v_hist[-1] - v_hist[-2]) / dt

    # Nonlinear terms at final time
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    ux = np.fft.ifft2(1j * kx * u_hat).real
    uy = np.fft.ifft2(1j * ky * u_hat).real
    vx = np.fft.ifft2(1j * kx * v_hat).real
    vy = np.fft.ifft2(1j * ky * v_hat).real
    nonlinear_u = u * ux + v * uy
    nonlinear_v = u * vx + v * vy

    # Laplacian
    lap_u = np.fft.ifft2(-k2 * u_hat).real
    lap_v = np.fft.ifft2(-k2 * v_hat).real

    # Pressure gradient (from projection step)
    div_hat = 1j * kx * u_hat + 1j * ky * v_hat
    p_hat = div_hat / k2
    p_hat[0,0] = 0.0
    px = np.fft.ifft2(1j * kx * p_hat).real
    py = np.fft.ifft2(1j * ky * p_hat).real

    # Residuals: u_t + (u·∇)u + ∇p - nu Δu = 0
    res_u = u_t + nonlinear_u + px - nu * lap_u
    res_v = v_t + nonlinear_v + py - nu * lap_v
    residual = np.stack([res_u, res_v], axis=0)

    return {
        'u': u_final,
        'coords': coords,
        'residual': residual
    }
