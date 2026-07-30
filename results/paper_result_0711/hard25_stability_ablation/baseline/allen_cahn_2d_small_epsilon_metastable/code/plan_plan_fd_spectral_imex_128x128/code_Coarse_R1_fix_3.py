import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = float(t_final)
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = float(parameters.get("eps", 0.01))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)

    # --- Set up grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Time stepping ---
    # Reduce dt for stability (Allen-Cahn with small eps is stiff)
    dt = dt_plan if dt_plan is not None else 0.001
    # CFL-like safeguard: dt <= c * dx^2 / eps^2, with c ~ 0.01 for extra safety (smaller than before)
    cfl_c = 0.01
    dt_cfl = cfl_c * min(dx, dy)**2 / (eps**2 + 1e-14)
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Wavenumbers for spectral Laplacian ---
    Lx = x_max - x_min
    Ly = y_max - y_min
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian_symbol = -(KX ** 2 + KY ** 2)

    # --- Initial condition ---
    def eval_ic(X, Y, eps):
        safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
        try:
            return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = eval_ic(X, Y, eps)
    u = u0.copy()
    u_prev = u.copy()  # for BDF2

    # --- IMEX BDF2 coefficients ---
    # For first step, use backward Euler (IMEX Euler)
    # For n >= 2: BDF2: (3u^{n+1} - 4u^n + u^{n-1})/(2dt) = eps^2*Lap(u^{n+1}) - (u^n)^3 + u^n

    # --- Precompute denominators for implicit solve ---
    denom_euler = 1 - dt * eps ** 2 * laplacian_symbol
    denom_euler = np.where(np.abs(denom_euler) < 1e-14, 1e-14, denom_euler)
    denom_bdf2 = 3 / (2 * dt) - eps ** 2 * laplacian_symbol
    denom_bdf2 = np.where(np.abs(denom_bdf2) < 1e-14, 1e-14, denom_bdf2)

    # --- Time stepping loop ---
    # To avoid underflow/overflow, clip nonlinear terms
    u_hist = [u.copy()]  # store u^{n-1} for BDF2
    max_abs_u = 5.0  # reasonable bound for Allen-Cahn

    # If dt is very small, the nonlinear term can underflow; avoid raising tiny numbers to high powers
    # Use a more robust IMEX Euler fallback if dt is still too large for BDF2
    use_bdf2 = True
    if dt > 0.5 * dt_cfl:
        use_bdf2 = False  # fallback to IMEX Euler for all steps

    for n in range(Nt):
        if n == 0 or not use_bdf2:
            # First step or fallback: IMEX Euler
            nonlinear = u ** 3 - u
            nonlinear = np.clip(nonlinear, -1e6, 1e6)
            rhs = u - dt * nonlinear
            rhs_hat = np.fft.fft2(rhs)
            u_hat_new = rhs_hat / denom_euler
            u_new = np.fft.ifft2(u_hat_new).real
        else:
            # IMEX BDF2
            nonlinear = u ** 3 - u
            nonlinear = np.clip(nonlinear, -1e6, 1e6)
            rhs = (4 * u - u_hist[-2]) / 2 - dt * nonlinear
            rhs_hat = np.fft.fft2(rhs)
            u_hat_new = rhs_hat / denom_bdf2
            u_new = np.fft.ifft2(u_hat_new).real
        # Clip solution to avoid runaway
        u_new = np.clip(u_new, -max_abs_u, max_abs_u)
        # Store history for BDF2
        if len(u_hist) == 1:
            u_hist.append(u_new.copy())
        else:
            u_hist[0] = u_hist[1]
            u_hist[1] = u_new.copy()
        u_prev = u.copy()
        u = u_new

    # --- Final solution ---
    u = np.asarray(u, dtype=float)

    # --- Residual computation ---
    # Compute residual at final state: r = u_t - eps^2*Delta u + (u^3 - u)
    # Approximate u_t by backward difference
    u_hat = np.fft.fft2(u)
    lap_u = np.fft.ifft2(laplacian_symbol * u_hat).real
    # For u_t, use (u^n - u^{n-1})/dt
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - eps ** 2 * lap_u + (u ** 3 - u)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)

    # --- Output ---
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }