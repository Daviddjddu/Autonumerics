import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # x and y bounds may be lists, so extract min/max
    x_bound = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_bound = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_bound[0]), float(x_bound[1])
    y_min, y_max = float(y_bound[0]), float(y_bound[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 96))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 96))
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time ---
    # Default t0, t1
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    dt = float(plan.get("time_stepping", {}).get("dt", 0.0025))
    t_final = t1
    Nt = int(np.round((t_final - t0) / dt))
    if Nt < 1:
        Nt = 1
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
        if cutoff > 0:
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
    # Linear operator in Fourier: L_hat = -eps^2*K4 - K2
    L_hat = -eps**2 * K4 - K2
    # Crank-Nicolson for linear, explicit Euler for nonlinear
    # (I - dt/2*L_hat) u^{n+1}_hat = (I + dt/2*L_hat) u^n_hat + dt * N_hat^n
    u_hat = np.fft.fft2(u)
    I = np.ones_like(K2)
    A = I - 0.5*dt*L_hat
    B = I + 0.5*dt*L_hat
    # Store previous u_hat for residual computation
    u_hat_prev = u_hat.copy()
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
        # Save previous u_hat for residual
        u_hat_prev = u_hat
        # Solve for next u_hat
        u_hat = rhs / A
    # --- Final solution in physical space ---
    u = np.fft.ifft2(u_hat).real
    # --- Residual computation ---
    # Compute residual at final state: r = u_t - Lap(-eps^2*Lap u + u^3 - u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t = (u - u_prev) / dt
    # Compute Lap(-eps^2*Lap u + u^3 - u)
    u_hat_now = np.fft.fft2(u)
    u3_now = u**3
    u3_now_hat = np.fft.fft2(u3_now)
    u3_now_hat[~dealias] = 0.0
    # -eps^2*Lap u: -eps^2*(-K2)*u_hat = eps^2*K2*u_hat
    minus_eps2_lap_u_hat = eps**2 * K2 * u_hat_now
    # -u: -u_hat_now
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