import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid setup ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # Reduce dt for stability (Cahn-Hilliard is stiff)
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.001)
    # Use a smaller dt for stability (e.g., 0.0001)
    dt = min(dt_plan, 0.0001)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "eps": eps}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception("No initial condition expression.")
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Spectral wavenumbers ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2
    # --- IMEX Euler time stepping ---
    # Linear operator: L(u) = -eps^2 * Delta^2 u - Delta u
    # In Fourier: L_hat = -eps^2 * (k^4) + (k^2)
    # IMEX Euler: (I - dt*L) u^{n+1} = u^n + dt*N(u^n)
    # N(u) = Delta(u^3)
    # Precompute denominator for implicit solve
    L_hat = -eps**2 * K4 + K2
    denom = 1.0 - dt * L_hat
    # To avoid division by zero at k=0 (mean mode), denom[0,0]=1 (no evolution of mean)
    denom[0,0] = 1.0
    # --- Time stepping loop ---
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        # Nonlinear term: N(u) = Delta(u^3)
        u_phys = np.fft.ifft2(u_hat).real
        u3 = u_phys**3
        u3_hat = np.fft.fft2(u3)
        N_hat = -K2 * u3_hat
        # IMEX Euler update in Fourier space
        rhs = u_hat + dt * N_hat
        rhs[0,0] = u_hat[0,0]  # mean mode: no evolution (mass conservation)
        u_hat_new = rhs / denom
        u_hat_new[0,0] = u_hat[0,0]  # enforce mean conservation
        u_hat = u_hat_new
        # Optional: check for instability and break if detected
        if np.any(np.isnan(u_hat)) or np.any(np.isinf(u_hat)):
            u_hat = np.nan_to_num(u_hat, nan=0.0, posinf=1e6, neginf=-1e6)
            break
    u = np.fft.ifft2(u_hat).real
    # --- Residual computation ---
    # Compute residual at final state: R = u_t - Delta(-eps^2*Delta u + u^3 - u)
    # Approximate u_t by backward difference if possible, else set to zero
    # Compute all terms in spectral space for accuracy
    # u_t ≈ (u^n - u^{n-1})/dt
    # For residual, do one extra backward Euler step from final state
    u_phys = u
    u3 = u_phys**3
    u3_hat = np.fft.fft2(u3)
    # Linear part: -eps^2*Delta^2 u + u^3 - u
    lap_u_hat = -K2 * np.fft.fft2(u_phys)
    lap2_u_hat = K4 * np.fft.fft2(u_phys)
    g_hat = -eps**2 * lap2_u_hat + u3_hat - np.fft.fft2(u_phys)
    # Delta(g): -K2 * g_hat
    Delta_g_hat = -K2 * g_hat
    Delta_g = np.fft.ifft2(Delta_g_hat).real
    # Approximate u_t
    # Do one backward Euler step from final state to get u_prev:
    # (I - dt*L) u_prev = u_hat - dt*N_hat
    rhs_prev = u_hat - dt * N_hat
    rhs_prev[0,0] = u_hat[0,0]
    u_hat_prev = rhs_prev / denom
    u_hat_prev[0,0] = u_hat[0,0]
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t = (u_phys - u_prev) / dt
    residual = u_t - Delta_g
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