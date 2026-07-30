import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse domain and grid ---
    def parse_domain_and_grid(pde_spec, plan):
        # Domain bounds
        dom = pde_spec.get("domain", {})
        bounds = dom.get("bounds", {})
        x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
        y_min, y_max = bounds.get("y", [0.0, 2 * np.pi])
        z_min, z_max = bounds.get("z", [0.0, 2 * np.pi])
        # Grid sizes
        sd = plan.get("spatial_discretization", {})
        Nx = sd.get("Nx", 32)
        Ny = sd.get("Ny", 32)
        Nz = sd.get("Nz", 32)
        # 1D coordinates
        x = np.linspace(x_min, x_max, Nx, endpoint=False)
        y = np.linspace(y_min, y_max, Ny, endpoint=False)
        z = np.linspace(z_min, z_max, Nz, endpoint=False)
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dz = (z_max - z_min) / Nz
        return x, y, z, dx, dy, dz, Nx, Ny, Nz

    # --- Helper: Parse time stepping ---
    def parse_time_stepping(pde_spec, plan):
        # t_span/final_time from PDE spec takes precedence
        t0 = 0.0
        t1 = 1.0
        if "t_span" in pde_spec:
            t0, t1 = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t1 = float(pde_spec["final_time"])
        ts = plan.get("time_stepping", {})
        dt = ts.get("dt", None)
        Nt = ts.get("Nt", None)
        # If dt is missing, use a safe CFL
        if dt is None:
            # For Maxwell, c=1, spectral, so dt <= 0.4*dx/c
            dx = dy = dz = 2 * np.pi / 32
            c = pde_spec.get("parameters", {}).get("c", 1.0)
            dt = 0.4 * min(dx, dy, dz) / c
        # Compute Nt to land exactly on t1
        if Nt is None:
            Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
        t_array = np.linspace(t0, t1, Nt + 1)
        return dt, Nt, t_array

    # --- Helper: Evaluate initial condition expressions ---
    def eval_ic_expr(expr, x, y, z):
        # expr: string like "(0, np.sin(x), 0)"
        try:
            # x, y, z are 3D meshgrids
            safe_dict = {"np": np, "x": x, "y": y, "z": z}
            val = eval(expr, {"__builtins__": {}}, safe_dict)
            val = tuple(np.asarray(v, dtype=float) for v in val)
            return val
        except Exception:
            # fallback: zero field
            shape = x.shape
            return (np.zeros(shape), np.zeros(shape), np.zeros(shape))

    # --- Helper: Compute curl with periodic BCs using spectral derivatives ---
    def spectral_curl(Fx, Fy, Fz, kx, ky, kz):
        # F* are 3D arrays, k* are 1D arrays
        # Compute FFTs
        Fx_hat = np.fft.fftn(Fx)
        Fy_hat = np.fft.fftn(Fy)
        Fz_hat = np.fft.fftn(Fz)
        # Broadcasting kx, ky, kz to 3D
        KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
        # i * (curl F)_x = i*(dFz/dy - dFy/dz)
        curl_x_hat = 1j * (KY * Fz_hat - KZ * Fy_hat)
        curl_y_hat = 1j * (KZ * Fx_hat - KX * Fz_hat)
        curl_z_hat = 1j * (KX * Fy_hat - KY * Fx_hat)
        # Inverse FFT to real space
        curl_x = np.fft.ifftn(curl_x_hat).real
        curl_y = np.fft.ifftn(curl_y_hat).real
        curl_z = np.fft.ifftn(curl_z_hat).real
        return curl_x, curl_y, curl_z

    # --- Helper: Compute divergence (for residual) ---
    def spectral_div(Fx, Fy, Fz, kx, ky, kz):
        Fx_hat = np.fft.fftn(Fx)
        Fy_hat = np.fft.fftn(Fy)
        Fz_hat = np.fft.fftn(Fz)
        KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
        div_hat = 1j * (KX * Fx_hat + KY * Fy_hat + KZ * Fz_hat)
        div = np.fft.ifftn(div_hat).real
        return div

    # --- Parse domain, grid, and time ---
    x, y, z, dx, dy, dz, Nx, Ny, Nz = parse_domain_and_grid(pde_spec, plan)
    dt, Nt, t_array = parse_time_stepping(pde_spec, plan)

    # --- Build meshgrid for ICs ---
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    E_expr = ic.get("E", "(0, np.sin(x), 0)")
    B_expr = ic.get("B", "(0, 0, np.sin(x))")
    E0 = eval_ic_expr(E_expr, X, Y, Z)
    B0 = eval_ic_expr(B_expr, X, Y, Z)
    # Each E0, B0 is tuple of (Nx,Ny,Nz) arrays

    # --- Prepare spectral wave numbers for periodic box ---
    Lx = x[-1] + (x[1] - x[0]) - x[0]
    Ly = y[-1] + (y[1] - y[0]) - y[0]
    Lz = z[-1] + (z[1] - z[0]) - z[0]
    kx = np.fft.fftfreq(Nx, d=(Lx / Nx)) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=(Ly / Ny)) * 2 * np.pi
    kz = np.fft.fftfreq(Nz, d=(Lz / Nz)) * 2 * np.pi

    # --- Time stepping: RK4 for Maxwell ---
    c = pde_spec.get("parameters", {}).get("c", 1.0)

    # Allocate fields
    Ex, Ey, Ez = [arr.copy() for arr in E0]
    Bx, By, Bz = [arr.copy() for arr in B0]

    # For memory safety, only store final state
    for n in range(Nt):
        # RK4 stages
        # Stage 1
        c1_Ex, c1_Ey, c1_Ez = spectral_curl(Bx, By, Bz, kx, ky, kz)
        c1_Bx, c1_By, c1_Bz = spectral_curl(Ex, Ey, Ez, kx, ky, kz)
        k1_Ex = c * c1_Ex
        k1_Ey = c * c1_Ey
        k1_Ez = c * c1_Ez
        k1_Bx = -c * c1_Bx
        k1_By = -c * c1_By
        k1_Bz = -c * c1_Bz

        # Stage 2
        Ex2 = Ex + 0.5 * dt * k1_Ex
        Ey2 = Ey + 0.5 * dt * k1_Ey
        Ez2 = Ez + 0.5 * dt * k1_Ez
        Bx2 = Bx + 0.5 * dt * k1_Bx
        By2 = By + 0.5 * dt * k1_By
        Bz2 = Bz + 0.5 * dt * k1_Bz
        c2_Ex, c2_Ey, c2_Ez = spectral_curl(Bx2, By2, Bz2, kx, ky, kz)
        c2_Bx, c2_By, c2_Bz = spectral_curl(Ex2, Ey2, Ez2, kx, ky, kz)
        k2_Ex = c * c2_Ex
        k2_Ey = c * c2_Ey
        k2_Ez = c * c2_Ez
        k2_Bx = -c * c2_Bx
        k2_By = -c * c2_By
        k2_Bz = -c * c2_Bz

        # Stage 3
        Ex3 = Ex + 0.5 * dt * k2_Ex
        Ey3 = Ey + 0.5 * dt * k2_Ey
        Ez3 = Ez + 0.5 * dt * k2_Ez
        Bx3 = Bx + 0.5 * dt * k2_Bx
        By3 = By + 0.5 * dt * k2_By
        Bz3 = Bz + 0.5 * dt * k2_Bz
        c3_Ex, c3_Ey, c3_Ez = spectral_curl(Bx3, By3, Bz3, kx, ky, kz)
        c3_Bx, c3_By, c3_Bz = spectral_curl(Ex3, Ey3, Ez3, kx, ky, kz)
        k3_Ex = c * c3_Ex
        k3_Ey = c * c3_Ey
        k3_Ez = c * c3_Ez
        k3_Bx = -c * c3_Bx
        k3_By = -c * c3_By
        k3_Bz = -c * c3_Bz

        # Stage 4
        Ex4 = Ex + dt * k3_Ex
        Ey4 = Ey + dt * k3_Ey
        Ez4 = Ez + dt * k3_Ez
        Bx4 = Bx + dt * k3_Bx
        By4 = By + dt * k3_By
        Bz4 = Bz + dt * k3_Bz
        c4_Ex, c4_Ey, c4_Ez = spectral_curl(Bx4, By4, Bz4, kx, ky, kz)
        c4_Bx, c4_By, c4_Bz = spectral_curl(Ex4, Ey4, Ez4, kx, ky, kz)
        k4_Ex = c * c4_Ex
        k4_Ey = c * c4_Ey
        k4_Ez = c * c4_Ez
        k4_Bx = -c * c4_Bx
        k4_By = -c * c4_By
        k4_Bz = -c * c4_Bz

        # Update
        Ex += (dt / 6.0) * (k1_Ex + 2 * k2_Ex + 2 * k3_Ex + k4_Ex)
        Ey += (dt / 6.0) * (k1_Ey + 2 * k2_Ey + 2 * k3_Ey + k4_Ey)
        Ez += (dt / 6.0) * (k1_Ez + 2 * k2_Ez + 2 * k3_Ez + k4_Ez)
        Bx += (dt / 6.0) * (k1_Bx + 2 * k2_Bx + 2 * k3_Bx + k4_Bx)
        By += (dt / 6.0) * (k1_By + 2 * k2_By + 2 * k3_By + k4_By)
        Bz += (dt / 6.0) * (k1_Bz + 2 * k2_Bz + 2 * k3_Bz + k4_Bz)

    # --- Output: Stack E and B into u ---
    # u shape: (6, Nx, Ny, Nz), order: [Ex, Ey, Ez, Bx, By, Bz]
    u = np.stack([Ex, Ey, Ez, Bx, By, Bz], axis=0)

    # --- Residual computation ---
    # For Maxwell: residual is time derivative minus RHS at final time
    # Approximate time derivative using last step (backward difference)
    # For memory safety, recompute one backward Euler step
    # (u^n - u^{n-1})/dt - RHS(u^n)
    # We'll do: residual_E = (E^n - E^{n-1})/dt - curl B^n
    #           residual_B = (B^n - B^{n-1})/dt + curl E^n

    # Rewind one step for residual
    Ex_prev, Ey_prev, Ez_prev = [arr.copy() for arr in E0]
    Bx_prev, By_prev, Bz_prev = [arr.copy() for arr in B0]
    # Step forward Nt-1 steps
    for n in range(Nt - 1):
        # RK4 as above (copy-paste for brevity)
        c1_Ex, c1_Ey, c1_Ez = spectral_curl(Bx_prev, By_prev, Bz_prev, kx, ky, kz)
        c1_Bx, c1_By, c1_Bz = spectral_curl(Ex_prev, Ey_prev, Ez_prev, kx, ky, kz)
        k1_Ex = c * c1_Ex
        k1_Ey = c * c1_Ey
        k1_Ez = c * c1_Ez
        k1_Bx = -c * c1_Bx
        k1_By = -c * c1_By
        k1_Bz = -c * c1_Bz

        Ex2 = Ex_prev + 0.5 * dt * k1_Ex
        Ey2 = Ey_prev + 0.5 * dt * k1_Ey
        Ez2 = Ez_prev + 0.5 * dt * k1_Ez
        Bx2 = Bx_prev + 0.5 * dt * k1_Bx
        By2 = By_prev + 0.5 * dt * k1_By
        Bz2 = Bz_prev + 0.5 * dt * k1_Bz
        c2_Ex, c2_Ey, c2_Ez = spectral_curl(Bx2, By2, Bz2, kx, ky, kz)
        c2_Bx, c2_By, c2_Bz = spectral_curl(Ex2, Ey2, Ez2, kx, ky, kz)
        k2_Ex = c * c2_Ex
        k2_Ey = c * c2_Ey
        k2_Ez = c * c2_Ez
        k2_Bx = -c * c2_Bx
        k2_By = -c * c2_By
        k2_Bz = -c * c2_Bz

        Ex3 = Ex_prev + 0.5 * dt * k2_Ex
        Ey3 = Ey_prev + 0.5 * dt * k2_Ey
        Ez3 = Ez_prev + 0.5 * dt * k2_Ez
        Bx3 = Bx_prev + 0.5 * dt * k2_Bx
        By3 = By_prev + 0.5 * dt * k2_By
        Bz3 = Bz_prev + 0.5 * dt * k2_Bz
        c3_Ex, c3_Ey, c3_Ez = spectral_curl(Bx3, By3, Bz3, kx, ky, kz)
        c3_Bx, c3_By, c3_Bz = spectral_curl(Ex3, Ey3, Ez3, kx, ky, kz)
        k3_Ex = c * c3_Ex
        k3_Ey = c * c3_Ey
        k3_Ez = c * c3_Ez
        k3_Bx = -c * c3_Bx
        k3_By = -c * c3_By
        k3_Bz = -c * c3_Bz

        Ex4 = Ex_prev + dt * k3_Ex
        Ey4 = Ey_prev + dt * k3_Ey
        Ez4 = Ez_prev + dt * k3_Ez
        Bx4 = Bx_prev + dt * k3_Bx
        By4 = By_prev + dt * k3_By
        Bz4 = Bz_prev + dt * k3_Bz
        c4_Ex, c4_Ey, c4_Ez = spectral_curl(Bx4, By4, Bz4, kx, ky, kz)
        c4_Bx, c4_By, c4_Bz = spectral_curl(Ex4, Ey4, Ez4, kx, ky, kz)
        k4_Ex = c * c4_Ex
        k4_Ey = c * c4_Ey
        k4_Ez = c * c4_Ez
        k4_Bx = -c * c4_Bx
        k4_By = -c * c4_By
        k4_Bz = -c * c4_Bz

        Ex_prev += (dt / 6.0) * (k1_Ex + 2 * k2_Ex + 2 * k3_Ex + k4_Ex)
        Ey_prev += (dt / 6.0) * (k1_Ey + 2 * k2_Ey + 2 * k3_Ey + k4_Ey)
        Ez_prev += (dt / 6.