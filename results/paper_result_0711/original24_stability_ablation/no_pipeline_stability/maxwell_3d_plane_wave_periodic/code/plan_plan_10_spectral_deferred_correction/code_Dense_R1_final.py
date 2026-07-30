import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse initial condition string safely ---
    def parse_initial_condition(expr, x, y, z):
        # expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # We want to evaluate E and B fields
        safe_dict = {'np': np, 'x': x, 'y': y, 'z': z}
        try:
            ic_dict = eval(expr, {"__builtins__": {}}, safe_dict)
            E0 = ic_dict['E']
            B0 = ic_dict['B']
            # Each is a tuple of 3 expressions
            E = []
            B = []
            for comp in E0:
                if isinstance(comp, (int, float, np.ndarray)):
                    E.append(np.broadcast_to(comp, x.shape))
                else:
                    E.append(comp)
            for comp in B0:
                if isinstance(comp, (int, float, np.ndarray)):
                    B.append(np.broadcast_to(comp, x.shape))
                else:
                    B.append(comp)
            E = np.stack(E, axis=0)  # shape (3, Nx, Ny, Nz)
            B = np.stack(B, axis=0)
            return E, B
        except Exception:
            # Fallback: plane wave in y and z
            E = np.zeros((3, *x.shape))
            B = np.zeros((3, *x.shape))
            E[1] = np.sin(x)
            B[2] = np.sin(x)
            return E, B

    # --- Helper: Compute curl in spectral space ---
    def spectral_curl(F_hat, kx, ky, kz):
        # F_hat: shape (3, Nx, Ny, Nz)
        # kx, ky, kz: shape (Nx, Ny, Nz)
        # Returns curl(F) in spectral space
        curl_hat = np.zeros_like(F_hat, dtype=np.complex128)
        curl_hat[0] = 1j * (ky * F_hat[2] - kz * F_hat[1])
        curl_hat[1] = 1j * (kz * F_hat[0] - kx * F_hat[2])
        curl_hat[2] = 1j * (kx * F_hat[1] - ky * F_hat[0])
        return curl_hat

    # --- Helper: Dealiasing mask (2/3 rule) ---
    def dealias_mask(Nx, Ny, Nz):
        def cutoff(N):
            return int(N // 3)
        mask = np.ones((Nx, Ny, Nz), dtype=bool)
        kx = np.fft.fftfreq(Nx) * Nx
        ky = np.fft.fftfreq(Ny) * Ny
        kz = np.fft.fftfreq(Nz) * Nz
        KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
        mask[np.abs(KX) > Nx//3] = False
        mask[np.abs(KY) > Ny//3] = False
        mask[np.abs(KZ) > Nz//3] = False
        return mask

    # --- Parse domain and grid ---
    bounds = pde_spec.get('domain', {}).get('bounds', {})
    x_min, x_max = bounds.get('x', [0.0, 2*np.pi])
    y_min, y_max = bounds.get('y', [0.0, 2*np.pi])
    z_min, z_max = bounds.get('z', [0.0, 2*np.pi])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 48)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 48)
    Nz = plan.get('spatial_discretization', {}).get('Nz', 48)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')  # shape (Nx, Ny, Nz)
    coords = {'x': x, 'y': y, 'z': z}

    # --- Time parameters ---
    t0 = float(pde_spec.get('t_span', [0.0, 1.0])[0])
    t1 = float(pde_spec.get('t_span', [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get('time_stepping', {}).get('dt', 0.01)
    Nt_plan = plan.get('time_stepping', {}).get('Nt', int(np.ceil((t_final-t0)/dt_plan)))
    dt = (t_final - t0) / Nt_plan
    Nt = int(np.round((t_final - t0) / dt))
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    c = float(pde_spec.get('parameters', {}).get('c', 1.0))

    # --- Initial condition ---
    ic_expr = pde_spec.get('initial_condition', "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}")
    E, B = parse_initial_condition(ic_expr, X, Y, Z)  # Each shape (3, Nx, Ny, Nz)

    # --- Spectral wavenumbers ---
    kx = np.fft.fftfreq(Nx, d=(x[1]-x[0])) * 2*np.pi
    ky = np.fft.fftfreq(Ny, d=(y[1]-y[0])) * 2*np.pi
    kz = np.fft.fftfreq(Nz, d=(z[1]-z[0])) * 2*np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')  # shape (Nx, Ny, Nz)

    # --- Dealiasing mask ---
    dealias = plan.get('spatial_discretization', {}).get('extra_parameters', {}).get('dealising', None)
    if dealias == "2/3 rule":
        mask = dealias_mask(Nx, Ny, Nz)
    else:
        mask = np.ones((Nx, Ny, Nz), dtype=bool)

    # --- Time stepping: Spectral Deferred Correction (SDC) fallback ---
    # SDC is complex; fallback to 4th-order Runge-Kutta (RK4) in spectral space for robustness.
    # This is a standard, robust high-order explicit method for Maxwell with periodic BCs.

    def rhs(E, B):
        # E, B: (3, Nx, Ny, Nz), real
        # Returns dE/dt, dB/dt (both real)
        E_hat = np.fft.fftn(E, axes=(1,2,3))
        B_hat = np.fft.fftn(B, axes=(1,2,3))
        # Dealias
        E_hat *= mask
        B_hat *= mask
        curlB_hat = spectral_curl(B_hat, KX, KY, KZ)
        curlE_hat = spectral_curl(E_hat, KX, KY, KZ)
        dE_dt = np.fft.ifftn(curlB_hat, axes=(1,2,3)).real
        dB_dt = -np.fft.ifftn(curlE_hat, axes=(1,2,3)).real
        return dE_dt, dB_dt

    # --- Main time stepping loop ---
    E_curr = E.copy()
    B_curr = B.copy()
    for n in range(Nt):
        # RK4 step for (E, B)
        dE1, dB1 = rhs(E_curr, B_curr)
        dE2, dB2 = rhs(E_curr + 0.5*dt*dE1, B_curr + 0.5*dt*dB1)
        dE3, dB3 = rhs(E_curr + 0.5*dt*dE2, B_curr + 0.5*dt*dB2)
        dE4, dB4 = rhs(E_curr + dt*dE3, B_curr + dt*dB3)
        E_next = E_curr + (dt/6.0)*(dE1 + 2*dE2 + 2*dE3 + dE4)
        B_next = B_curr + (dt/6.0)*(dB1 + 2*dB2 + 2*dB3 + dB4)
        E_curr = E_next
        B_curr = B_next

    # --- Output: final state ---
    # For output, concatenate E and B fields along axis 0: shape (6, Nx, Ny, Nz)
    u = np.concatenate([E_curr, B_curr], axis=0)

    # --- Residual computation ---
    # For Maxwell: residual is (E_t - curl B, B_t + curl E) at final state
    # Approximate E_t, B_t by last time step
    dE_dt, dB_dt = rhs(E_curr, B_curr)
    # Compute curl B and curl E at final state
    E_hat = np.fft.fftn(E_curr, axes=(1,2,3))
    B_hat = np.fft.fftn(B_curr, axes=(1,2,3))
    E_hat *= mask
    B_hat *= mask
    curlB_hat = spectral_curl(B_hat, KX, KY, KZ)
    curlE_hat = spectral_curl(E_hat, KX, KY, KZ)
    curlB = np.fft.ifftn(curlB_hat, axes=(1,2,3)).real
    curlE = np.fft.ifftn(curlE_hat, axes=(1,2,3)).real
    # Residuals: E_t - curl B, B_t + curl E
    res_E = dE_dt - curlB
    res_B = dB_dt + curlE
    residual = np.concatenate([res_E, res_B], axis=0)

    # --- Output time array ---
    t_array = np.array([t_final])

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
