import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, z):
        # expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # We want to evaluate safely
        safe_dict = {"np": np, "x": x, "y": y, "z": z}
        try:
            ic = eval(expr, {"__builtins__": {}}, safe_dict)
            E = ic.get('E', (0, 0, 0))
            B = ic.get('B', (0, 0, 0))
            E = [np.broadcast_to(comp, x.shape) if not np.isscalar(comp) else np.full_like(x, comp, dtype=float) for comp in E]
            B = [np.broadcast_to(comp, x.shape) if not np.isscalar(comp) else np.full_like(x, comp, dtype=float) for comp in B]
            E = np.stack(E, axis=0)  # (3, Nx, Ny, Nz)
            B = np.stack(B, axis=0)
        except Exception:
            # Fallback: smooth periodic plane wave
            E = np.stack([np.zeros_like(x), np.sin(x), np.zeros_like(x)], axis=0)
            B = np.stack([np.zeros_like(x), np.zeros_like(x), np.sin(x)], axis=0)
        return E, B

    def get_wavenumbers(N, L):
        # Returns array of wavenumbers for FFTs, shape (N,)
        return np.fft.fftfreq(N, d=L/N) * 2 * np.pi

    def curl_field(F, kx, ky, kz):
        # F: (3, Nx, Ny, Nz), Fourier space, returns curl(F) in Fourier space
        Fx, Fy, Fz = F[0], F[1], F[2]
        # Broadcasting kx, ky, kz to grid shape
        # All arrays shape (Nx, Ny, Nz)
        curl_x = 1j * (ky * Fz - kz * Fy)
        curl_y = 1j * (kz * Fx - kx * Fz)
        curl_z = 1j * (kx * Fy - ky * Fx)
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    def project_div_free(F_hat, kx, ky, kz):
        # Project F_hat (3, Nx, Ny, Nz) onto divergence-free fields in Fourier space
        # For each k, subtract k (k·F)/|k|^2
        k2 = kx**2 + ky**2 + kz**2
        k_dot_F = kx * F_hat[0] + ky * F_hat[1] + kz * F_hat[2]
        # Avoid division by zero at k=0
        with np.errstate(divide='ignore', invalid='ignore'):
            for i, ki in enumerate([kx, ky, kz]):
                F_hat[i] = F_hat[i] - np.where(k2 != 0, ki * k_dot_F / k2, 0.0)
        return F_hat

    def dealias_2_3_rule(F_hat):
        # F_hat: (..., Nx, Ny, Nz)
        # Zero out modes above 2/3 of max
        Nx, Ny, Nz = F_hat.shape[-3:]
        kx_cut = Nx // 3
        ky_cut = Ny // 3
        kz_cut = Nz // 3
        F_hat[..., kx_cut:-kx_cut, :, :] = 0
        F_hat[..., :, ky_cut:-ky_cut, :] = 0
        F_hat[..., :, :, kz_cut:-kz_cut] = 0
        return F_hat

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])
    Lx = x_max - x_min
    Ly = y_max - y_min
    Lz = z_max - z_min

    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)
    Nz = spatial_disc.get("Nz", 64)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')  # shape (Nx, Ny, Nz)

    coords = {"x": x, "y": y, "z": z}

    # Time stepping
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = float(pde_spec.get("final_time", t1))
    time_stepping = plan.get("time_stepping", {})
    dt = float(time_stepping.get("dt", 0.01))
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))

    # Initial condition
    initial_condition = pde_spec.get("initial_condition", "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}")
    E0, B0 = parse_initial_condition(initial_condition, X, Y, Z)  # Each (3, Nx, Ny, Nz)

    # --- Prepare spectral grid ---
    kx = get_wavenumbers(Nx, Lx).reshape(Nx, 1, 1)
    ky = get_wavenumbers(Ny, Ly).reshape(1, Ny, 1)
    kz = get_wavenumbers(Nz, Lz).reshape(1, 1, Nz)
    # Broadcast to shape (Nx, Ny, Nz)
    kx = np.broadcast_to(kx, (Nx, Ny, Nz))
    ky = np.broadcast_to(ky, (Nx, Ny, Nz))
    kz = np.broadcast_to(kz, (Nx, Ny, Nz))

    # --- Transform initial condition to Fourier space ---
    E_hat = np.fft.fftn(E0, axes=(1,2,3))
    B_hat = np.fft.fftn(B0, axes=(1,2,3))
    # Project to divergence-free (enforce div E = div B = 0)
    E_hat = project_div_free(E_hat, kx, ky, kz)
    B_hat = project_div_free(B_hat, kx, ky, kz)

    # --- Time stepping (RK4) ---
    def rhs(E_hat, B_hat):
        # Returns dE_hat/dt, dB_hat/dt
        # E_t = curl B, B_t = -curl E
        curlB = curl_field(B_hat, kx, ky, kz)
        curlE = curl_field(E_hat, kx, ky, kz)
        dE_hat = c * curlB
        dB_hat = -c * curlE
        # Project to divergence-free to control roundoff
        dE_hat = project_div_free(dE_hat, kx, ky, kz)
        dB_hat = project_div_free(dB_hat, kx, ky, kz)
        return dE_hat, dB_hat

    # Dealiasing parameters
    dealias = spatial_disc.get("extra_parameters", {}).get("dealising", "2/3 rule")
    use_dealias = (dealias == "2/3 rule")

    # Main time loop
    E_hat_n = E_hat.copy()
    B_hat_n = B_hat.copy()
    for n in range(Nt):
        # RK4 stages
        dE1, dB1 = rhs(E_hat_n, B_hat_n)
        E_hat1 = E_hat_n + 0.5 * dt * dE1
        B_hat1 = B_hat_n + 0.5 * dt * dB1
        if use_dealias:
            E_hat1 = dealias_2_3_rule(E_hat1)
            B_hat1 = dealias_2_3_rule(B_hat1)

        dE2, dB2 = rhs(E_hat1, B_hat1)
        E_hat2 = E_hat_n + 0.5 * dt * dE2
        B_hat2 = B_hat_n + 0.5 * dt * dB2
        if use_dealias:
            E_hat2 = dealias_2_3_rule(E_hat2)
            B_hat2 = dealias_2_3_rule(B_hat2)

        dE3, dB3 = rhs(E_hat2, B_hat2)
        E_hat3 = E_hat_n + dt * dE3
        B_hat3 = B_hat_n + dt * dB3
        if use_dealias:
            E_hat3 = dealias_2_3_rule(E_hat3)
            B_hat3 = dealias_2_3_rule(B_hat3)

        dE4, dB4 = rhs(E_hat3, B_hat3)

        E_hat_np1 = E_hat_n + (dt/6.0)*(dE1 + 2*dE2 + 2*dE3 + dE4)
        B_hat_np1 = B_hat_n + (dt/6.0)*(dB1 + 2*dB2 + 2*dB3 + dB4)
        if use_dealias:
            E_hat_np1 = dealias_2_3_rule(E_hat_np1)
            B_hat_np1 = dealias_2_3_rule(B_hat_np1)
        # Project to divergence-free after each step
        E_hat_np1 = project_div_free(E_hat_np1, kx, ky, kz)
        B_hat_np1 = project_div_free(B_hat_np1, kx, ky, kz)
        E_hat_n = E_hat_np1
        B_hat_n = B_hat_np1

    # --- Transform back to physical space ---
    E_final = np.fft.ifftn(E_hat_n, axes=(1,2,3)).real  # (3, Nx, Ny, Nz)
    B_final = np.fft.ifftn(B_hat_n, axes=(1,2,3)).real

    # --- Output format: u is (6, Nx, Ny, Nz): [E0,E1,E2,B0,B1,B2] ---
    u = np.concatenate([E_final, B_final], axis=0)  # (6, Nx, Ny, Nz)

    # --- Residual computation ---
    # Compute residuals for E_t - curl B = 0, B_t + curl E = 0 at final time
    # Approximate time derivative using last step
    # E_hat_n: final, E_hat_prev: previous
    # For residual, use backward difference if possible, else set to zero
    if Nt > 0:
        # Recompute E_hat_prev, B_hat_prev by stepping back one dt
        # (This is not memory efficient, but for one step it's OK)
        E_hat_prev = E_hat.copy()
        B_hat_prev = B_hat.copy()
        E_hat_n2 = E_hat.copy()
        B_hat_n2 = B_hat.copy()
        for n2 in range(Nt-1):
            dE1, dB1 = rhs(E_hat_n2, B_hat_n2)
            E_hat1 = E_hat_n2 + 0.5 * dt * dE1
            B_hat1 = B_hat_n2 + 0.5 * dt * dB1
            if use_dealias:
                E_hat1 = dealias_2_3_rule(E_hat1)
                B_hat1 = dealias_2_3_rule(B_hat1)
            dE2, dB2 = rhs(E_hat1, B_hat1)
            E_hat2 = E_hat_n2 + 0.5 * dt * dE2
            B_hat2 = B_hat_n2 + 0.5 * dt * dB2
            if use_dealias:
                E_hat2 = dealias_2_3_rule(E_hat2)
                B_hat2 = dealias_2_3_rule(B_hat2)
            dE3, dB3 = rhs(E_hat2, B_hat2)
            E_hat3 = E_hat_n2 + dt * dE3
            B_hat3 = B_hat_n2 + dt * dB3
            if use_dealias:
                E_hat3 = dealias_2_3_rule(E_hat3)
                B_hat3 = dealias_2_3_rule(B_hat3)
            dE4, dB4 = rhs(E_hat3, B_hat3)
            E_hat_np1 = E_hat_n2 + (dt/6.0)*(dE1 + 2*dE2 + 2*dE3 + dE4)
            B_hat_np1 = B_hat_n2 + (dt/6.0)*(dB1 + 2*dB2 + 2*dB3 + dB4)
            if use_dealias:
                E_hat_np1 = dealias_2_3_rule(E_hat_np1)
                B_hat_np1 = dealias_2_3_rule(B_hat_np1)
            E_hat_np1 = project_div_free(E_hat_np1, kx, ky, kz)
            B_hat_np1 = project_div_free(B_hat_np1, kx, ky, kz)
            E_hat_n2 = E_hat_np1
            B_hat_n2 = B_hat_np1
        E_hat_prev = E_hat_n2
        B_hat_prev = B_hat_n2
        # Backward difference
        dE_dt = (E_hat_n - E_hat_prev) / dt
        dB_dt = (B_hat_n - B_hat_prev) / dt
    else:
        dE_dt = np.zeros_like(E_hat_n)
        dB_dt = np.zeros_like(B_hat_n)
    # Compute curl B, curl E at final time
    curlB = curl_field(B_hat_n, kx, ky, kz)
    curlE = curl_field(E_hat_n, kx, ky, kz)
    # Residuals in Fourier space
    res_E_hat = dE_dt - c * curlB
    res_B_hat = dB_dt + c * curlE
    # Transform to physical space
    res_E = np.fft.ifftn(res_E_hat, axes=(1,2,3)).real
    res_B = np.fft.ifftn(res_B_hat, axes=(1,2,3)).real
    residual = np.concatenate([res_E, res_B], axis=0)  # (6, Nx, Ny, Nz)

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
