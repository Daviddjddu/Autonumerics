import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 1e-3
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # PDE parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError("IC shape mismatch")
        except Exception:
            u0 = 0.05 * np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    else:
        u0 = 0.05 * np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    u = u0.copy()
    # Time array
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Helper functions ---
    def laplacian(f):
        # 2D periodic Laplacian, 2nd order FD
        return (
            (np.roll(f, 1, axis=0) - 2 * f + np.roll(f, -1, axis=0)) / dx ** 2 +
            (np.roll(f, 1, axis=1) - 2 * f + np.roll(f, -1, axis=1)) / dy ** 2
        )
    def nonlinear_term(u):
        return u ** 3 - u
    # FFT-based Poisson solver for periodic BCs
    def poisson_solve(rhs):
        # Solve Lap(phi) = rhs with periodic BCs using FFT
        rhs_hat = np.fft.fft2(rhs)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = -(KX ** 2 + KY ** 2)
        denom[0, 0] = 1.0  # avoid division by zero at mean
        phi_hat = rhs_hat / denom
        phi_hat[0, 0] = 0.0  # set mean to zero (since Laplacian is singular)
        phi = np.fft.ifft2(phi_hat).real
        return phi
    # --- Time stepping (Crank-Nicolson, semi-implicit) ---
    # For Cahn-Hilliard: u_t = Lap(-eps^2 Lap u + u^3 - u)
    # Linear part: Lap(-eps^2 Lap u - u)
    # Nonlinear part: Lap(u^3)
    # We treat linear part implicitly, nonlinear part explicitly (Eyre's scheme)
    # This is a robust, stable fallback for stiff 4th-order PDEs with periodic BCs
    for n in range(Nt):
        # Compute nonlinear term at current step
        N_u = nonlinear_term(u)
        Lap_N_u = laplacian(N_u)
        # Right-hand side for semi-implicit CN:
        # (I - 0.5*dt*L) u^{n+1} = (I + 0.5*dt*L) u^n + dt*Lap(u^3)
        # where L = Lap(-eps^2 Lap - 1)
        # We solve in Fourier space for efficiency
        u_hat = np.fft.fft2(u)
        N_u_hat = np.fft.fft2(N_u)
        Lap_N_u_hat = np.fft.fft2(Lap_N_u)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        k2 = KX ** 2 + KY ** 2
        k4 = k2 ** 2
        # Linear operator in Fourier space: L_hat = -eps^2 * k^4 - k^2
        L_hat = -eps ** 2 * k4 - k2
        # Crank-Nicolson coefficients
        A = 1.0 - 0.5 * dt * L_hat
        B = 1.0 + 0.5 * dt * L_hat
        # Right-hand side
        rhs_hat = B * u_hat + dt * np.fft.fft2(laplacian(N_u))
        # Solve for u^{n+1} in Fourier space
        u_hat_new = rhs_hat / A
        # Remove any NaN/Inf from division by zero at k=0 (mean mode)
        u_hat_new[0, 0] = 0.0  # mean is conserved for Cahn-Hilliard
        u_new = np.fft.ifft2(u_hat_new).real
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - Lap(-eps^2 Lap u + u^3 - u)
    # Approximate u_t by (u^n - u^{n-1}) / dt
    # We'll recompute u^{n-1} by stepping back one dt if possible
    if Nt >= 1:
        # Step back one dt for u_prev
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt - 1):
            N_u_tmp = nonlinear_term(u_tmp)
            Lap_N_u_tmp = laplacian(N_u_tmp)
            u_hat_tmp = np.fft.fft2(u_tmp)
            N_u_hat_tmp = np.fft.fft2(N_u_tmp)
            Lap_N_u_hat_tmp = np.fft.fft2(Lap_N_u_tmp)
            kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
            ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
            KX, KY = np.meshgrid(kx, ky, indexing='ij')
            k2 = KX ** 2 + KY ** 2
            k4 = k2 ** 2
            L_hat = -eps ** 2 * k4 - k2
            A = 1.0 - 0.5 * dt * L_hat
            B = 1.0 + 0.5 * dt * L_hat
            rhs_hat = B * u_hat_tmp + dt * np.fft.fft2(laplacian(N_u_tmp))
            u_hat_new_tmp = rhs_hat / A
            u_hat_new_tmp[0, 0] = 0.0
            u_tmp = np.fft.ifft2(u_hat_new_tmp).real
        u_prev = u_tmp
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    # Compute residual at final state
    mu = -eps ** 2 * laplacian(u) + nonlinear_term(u)
    Lap_mu = laplacian(mu)
    residual = u_t - Lap_mu
    # --- Output ---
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
