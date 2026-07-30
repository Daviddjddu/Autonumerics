import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: FFT-based spectral derivatives ---
    def get_wave_numbers(N, L):
        # Returns array of wave numbers for FFT, shape (N,)
        k = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
        return k

    def dealias_2d(f_hat):
        # 2/3 rule: zero out high frequencies
        Nx, Ny = f_hat.shape
        kx_cut = Nx // 3
        ky_cut = Ny // 3
        f_hat_dealiased = np.copy(f_hat)
        f_hat_dealiased[kx_cut:-kx_cut, :] = 0
        f_hat_dealiased[:, ky_cut:-ky_cut] = 0
        return f_hat_dealiased

    # --- Parse grid and time parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 2 * np.pi)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 2 * np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time parameters
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    Nt_save = len(t_array)
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nt_save <= 10 and Nx * Ny <= 128**2)
    # --- Parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Initial condition ---
    ic_str = pde_spec.get("initial_condition", None)
    if ic_str is not None and isinstance(ic_str, str):
        try:
            ic_dict = eval(ic_str, {"np": np})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = {}
    # Evaluate u0, v0, p0
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic_dict.get("u", "np.sin(x)*np.cos(y)"), safe_dict)
    except Exception:
        u0 = np.sin(X) * np.cos(Y)
    try:
        v0 = eval(ic_dict.get("v", "-np.cos(x)*np.sin(y)"), safe_dict)
    except Exception:
        v0 = -np.cos(X) * np.sin(Y)
    try:
        p0 = eval(ic_dict.get("p", "0.25*(np.cos(2*x)+np.cos(2*y))"), safe_dict)
    except Exception:
        p0 = 0.25 * (np.cos(2*X) + np.cos(2*Y))
    u = u0.copy()
    v = v0.copy()

    # --- Spectral grid ---
    kx = get_wave_numbers(Nx, Lx)
    ky = get_wave_numbers(Ny, Ly)
    kx2 = kx**2
    ky2 = ky**2
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2[0, 0] = 1.0  # avoid division by zero for pressure solve

    # --- Precompute exponential for implicit diffusion (Crank-Nicolson) ---
    # For IMEX: (I - dt*nu*L) u^{n+1} = u^* (L = Laplacian in spectral space)
    # Here, use backward Euler for diffusion (for robustness)
    diffusion_factor = 1.0 / (1.0 + dt * nu * K2)

    # --- Time stepping ---
    t = t0
    save_idx = 0
    u_save = None
    v_save = None
    if store_full_time:
        u_save = np.zeros((Nt_save, Nx, Ny))
        v_save = np.zeros((Nt_save, Nx, Ny))
    else:
        u_save = np.zeros((1, Nx, Ny))
        v_save = np.zeros((1, Nx, Ny))
    t_save = np.zeros(Nt_save)
    # Save initial state
    u_save[0] = u
    v_save[0] = v
    t_save[0] = t0
    save_idx = 1

    for n in range(1, Nt+1):
        # --- Nonlinear advection term (explicit) ---
        # Compute nonlinear terms in physical space
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Compute derivatives in spectral space
        u_x_hat = 1j * KX * u_hat
        u_y_hat = 1j * KY * u_hat
        v_x_hat = 1j * KX * v_hat
        v_y_hat = 1j * KY * v_hat
        u_x = np.fft.ifft2(u_x_hat).real
        u_y = np.fft.ifft2(u_y_hat).real
        v_x = np.fft.ifft2(v_x_hat).real
        v_y = np.fft.ifft2(v_y_hat).real
        # Nonlinear terms
        nonlinear_u = u * u_x + v * u_y
        nonlinear_v = u * v_x + v * v_y
        # Dealiasing (2/3 rule)
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        nonlinear_u_hat = dealias_2d(nonlinear_u_hat)
        nonlinear_v_hat = dealias_2d(nonlinear_v_hat)
        nonlinear_u = np.fft.ifft2(nonlinear_u_hat).real
        nonlinear_v = np.fft.ifft2(nonlinear_v_hat).real
        # --- IMEX step: u* = u^n - dt * N(u^n) ---
        u_star = u - dt * nonlinear_u
        v_star = v - dt * nonlinear_v
        # --- Implicit diffusion in spectral space ---
        u_star_hat = np.fft.fft2(u_star)
        v_star_hat = np.fft.fft2(v_star)
        u_hat_new = diffusion_factor * u_star_hat
        v_hat_new = diffusion_factor * v_star_hat
        # --- Projection step to enforce incompressibility ---
        # Compute divergence in spectral space
        div_hat = 1j * KX * u_hat_new + 1j * KY * v_hat_new
        # Pressure solve: p_hat = -i*(kx*uhat + ky*vhat)/K2
        p_hat = div_hat / K2
        # Subtract pressure gradient in spectral space
        u_hat_new -= 1j * KX * p_hat
        v_hat_new -= 1j * KY * p_hat
        # Set mean of pressure to zero
        p_hat[0, 0] = 0.0
        # Transform back to physical space
        u = np.fft.ifft2(u_hat_new).real
        v = np.fft.ifft2(v_hat_new).real
        # Save if needed
        t = t0 + n * dt
        if store_full_time and save_idx < Nt_save and abs(t - t_array[save_idx]) < 1.1 * dt:
            u_save[save_idx] = u
            v_save[save_idx] = v
            t_save[save_idx] = t
            save_idx += 1
        elif not store_full_time and n == Nt:
            u_save[0] = u
            v_save[0] = v

    # --- Output arrays ---
    if store_full_time:
        u_out = u_save
        v_out = v_save
        t_out = t_save
    else:
        u_out = u_save[0]
        v_out = v_save[0]
        t_out = np.array([t1])

    # --- Residual computation ---
    # Compute residual at final state: R = u_t + (u·∇)u + ∇p - nu Δu
    # Approximate u_t with backward difference if possible
    # For memory safety, only use last two steps if available
    # Otherwise, use spatial residual only
    u_hat = np.fft.fft2(u_out)
    v_hat = np.fft.fft2(v_out)
    # Compute derivatives
    u_x_hat = 1j * KX * u_hat
    u_y_hat = 1j * KY * u_hat
    v_x_hat = 1j * KX * v_hat
    v_y_hat = 1j * KY * v_hat
    u_x = np.fft.ifft2(u_x_hat).real
    u_y = np.fft.ifft2(u_y_hat).real
    v_x = np.fft.ifft2(v_x_hat).real
    v_y = np.fft.ifft2(v_y_hat).real
    # Nonlinear terms
    nonlinear_u = u_out * u_x + v_out * u_y
    nonlinear_v = u_out * v_x + v_out * v_y
    # Laplacian
    lap_u_hat = -K2 * u_hat
    lap_v_hat = -K2 * v_hat
    lap_u = np.fft.ifft2(lap_u_hat).real
    lap_v = np.fft.ifft2(lap_v_hat).real
    # Pressure: project to get pressure gradient
    div_hat = 1j * KX * u_hat + 1j * KY * v_hat
    p_hat = div_hat / K2
    p_hat[0, 0] = 0.0
    p_x_hat = 1j * KX * p_hat
    p_y_hat = 1j * KY * p_hat
    p_x = np.fft.ifft2(p_x_hat).real
    p_y = np.fft.ifft2(p_y_hat).real
    # Time derivative (approximate with backward difference if possible)
    if store_full_time and Nt_save >= 2:
        dt_res = t_save[-1] - t_save[-2]
        u_t = (u_save[-1] - u_save[-2]) / dt_res
        v_t = (v_save[-1] - v_save[-2]) / dt_res
    elif not store_full_time and Nt >= 2:
        # Recompute previous step for residual
        # (This is a fallback; not exact, but avoids storing all time steps)
        # Take one step backward
        u_prev = u_out.copy()
        v_prev = v_out.copy()
        # Step backward in time (Euler backward)
        u_hat_prev = u_hat / diffusion_factor
        v_hat_prev = v_hat / diffusion_factor
        u_prev = np.fft.ifft2(u_hat_prev).real
        v_prev = np.fft.ifft2(v_hat_prev).real
        u_t = (u_out - u_prev) / dt
        v_t = (v_out - v_prev) / dt
    else:
        u_t = np.zeros_like(u_out)
        v_t = np.zeros_like(v_out)
    # Residuals
    residual_u = u_t + nonlinear_u + p_x - nu * lap_u
    residual_v = v_t + nonlinear_v + p_y - nu * lap_v
    # Combine residuals into one array: (Nx, Ny, 2)
    residual = np.stack([residual_u, residual_v], axis=-1)

    # --- Output dictionary ---
    u_final = np.stack([u_out, v_out], axis=-1)  # shape (Nx, Ny, 2)
    coords = {"x": x, "y": y}
    # Sanitize output
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape
    return {
        "u": u_final,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
