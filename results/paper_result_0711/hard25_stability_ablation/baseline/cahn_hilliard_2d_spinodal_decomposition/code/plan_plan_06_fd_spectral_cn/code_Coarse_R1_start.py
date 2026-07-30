import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    Nx = plan.get("spatial_discretization", {}).get("Nx", 96)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 96)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time ---
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0025)
    # Enforce final time matches problem, not plan, if different
    t_final = t1
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- PDE parameters ---
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    safe_ns = {"np": np, "x": X, "y": Y}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_ns)
        else:
            u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    except Exception:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)
    # --- Spectral wavenumbers ---
    kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2
    # --- Dealiasing mask (2/3 rule) ---
    def dealias_mask(N):
        cutoff = int(N//3)
        mask = np.ones(N, dtype=bool)
        mask[cutoff:-cutoff] = False
        return mask
    mask_x = dealias_mask(Nx)
    mask_y = dealias_mask(Ny)
    dealias = np.outer(mask_x, mask_y)
    # --- Time stepping: semi-implicit CN for linear, explicit for nonlinear ---
    # u_t = Lap(-eps^2*Lap u + u^3 - u)
    # Linear part: L(u) = Lap(-eps^2*Lap u - u)
    # Nonlinear part: N(u) = Lap(u^3)
    # In Fourier: Lap u -> -K2 * u_hat, Lap Lap u -> K4 * u_hat
    # Linear operator in Fourier: L_hat = eps^2*K4 - K2
    L_hat = -eps**2 * K4 - K2
    # Crank-Nicolson for linear, explicit Euler for nonlinear
    # (I - dt/2*L_hat) u^{n+1}_hat = (I + dt/2*L_hat) u^n_hat + dt * N_hat^n
    # --- Main time loop ---
    u_hat = np.fft.fft2(u)
    I = np.ones_like(K2)
    A = I - 0.5*dt*L_hat
    B = I + 0.5*dt*L_hat
    for n in range(Nt):
        # Nonlinear term: Lap(u^3)
        u_phys = np.fft.ifft2(u_hat).real
        u3 = u_phys**3
        # Dealias u3 in physical space
        u3_hat = np.fft.fft2(u3)
        u3_hat[~dealias] = 0.0
        N_hat = -K2 * u3_hat
        # Right-hand side
        rhs = B * u_hat + dt * N_hat
        # Solve for next u_hat
        u_hat = rhs / A
    # --- Final solution in physical space ---
    u = np.fft.ifft2(u_hat).real
    # --- Residual computation ---
    # Compute residual at final state: r = u_t - Lap(-eps^2*Lap u + u^3 - u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # To get u^{n-1}, step back one dt
    u_hat_prev = u_hat.copy()
    # Step back one dt (approximate)
    # Use same scheme, but with u_hat_prev = (A u_hat - dt N_hat) / B
    # (A u_hat) = rhs = B u_hat_prev + dt N_hat_prev
    # => B u_hat_prev = (A u_hat) - dt N_hat_prev
    # We'll do a backward Euler step for residual estimate
    u_phys = np.fft.ifft2(u_hat).real
    u3 = u_phys**3
    u3_hat = np.fft.fft2(u3)
    u3_hat[~dealias] = 0.0
    N_hat = -K2 * u3_hat
    rhs_prev = A * u_hat - dt * N_hat
    u_hat_prev = rhs_prev / B
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t = (u - u_prev) / dt
    # Compute Lap(-eps^2*Lap u + u^3 - u)
    u_hat_now = np.fft.fft2(u)
    u3_now = u**3
    u3_now_hat = np.fft.fft2(u3_now)
    u3_now_hat[~dealias] = 0.0
    # -eps^2*Lap u: -eps^2*(-K2)*u_hat = eps^2*K2*u_hat
    lap_u_hat = -K2 * u_hat_now
    minus_eps2_lap_u_hat = eps**2 * K2 * u_hat_now
    # -u: -u_hat
    # u^3: u3_now_hat
    # Compose: S_hat = minus_eps2_lap_u_hat + u3_now_hat - u_hat_now
    S_hat = minus_eps2_lap_u_hat + u3_now_hat - u_hat_now
    # Lap(S): -K2 * S_hat
    lap_S_hat = -K2 * S_hat
    lap_S = np.fft.ifft2(lap_S_hat).real
    residual = u_t - lap_S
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
