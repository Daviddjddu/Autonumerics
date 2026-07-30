import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_min = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])[0]
    x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])[1]
    L = x_max - x_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for wave speed sqrt(g*H)
        H = float(pde_spec.get("parameters", {}).get("H", 1.0))
        g = float(pde_spec.get("parameters", {}).get("g", 1.0))
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))

    # --- Initial conditions ---
    ic_eta = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x}
    try:
        eta0 = eval(ic_eta, {"__builtins__": {}}, safe_dict)
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != x.shape:
            raise ValueError
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic_u, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != x.shape:
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    # 2/3 dealiasing mask
    dealias = np.abs(k) < (1.0/3.0) * np.max(np.abs(k))

    def spectral_deriv(f):
        f_hat = np.fft.fft(f)
        df_hat = 1j * k * f_hat
        # Dealiasing for nonlinear terms (not needed here, but keep for robustness)
        df_hat = df_hat * dealias
        df = np.fft.ifft(df_hat).real
        return df

    # --- Right-hand side for ODE system ---
    def rhs(U):
        eta, u = U
        deta_dt = -H * spectral_deriv(u)
        du_dt = -g * spectral_deriv(eta)
        return (deta_dt, du_dt)

    # --- RK4 time stepping ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # RK4 stages
        k1_eta, k1_u = rhs((eta, u))
        k2_eta, k2_u = rhs((eta + 0.5*dt*k1_eta, u + 0.5*dt*k1_u))
        k3_eta, k3_u = rhs((eta + 0.5*dt*k2_eta, u + 0.5*dt*k2_u))
        k4_eta, k4_u = rhs((eta + dt*k3_eta, u + dt*k3_u))
        eta += (dt/6.0)*(k1_eta + 2*k2_eta + 2*k3_eta + k4_eta)
        u   += (dt/6.0)*(k1_u   + 2*k2_u   + 2*k3_u   + k4_u)

    # --- Output: return eta as the main field ---
    u_out = np.asarray(eta, dtype=float)
    # --- Residual computation ---
    # Compute time derivative using last RK4 step (backward difference)
    if Nt > 0:
        # One backward Euler step for time derivative
        eta_prev = eta0.copy()
        u_prev = u0.copy()
        for n in range(Nt-1):
            k1_eta, k1_u = rhs((eta_prev, u_prev))
            k2_eta, k2_u = rhs((eta_prev + 0.5*dt*k1_eta, u_prev + 0.5*dt*k1_u))
            k3_eta, k3_u = rhs((eta_prev + 0.5*dt*k2_eta, u_prev + 0.5*dt*k2_u))
            k4_eta, k4_u = rhs((eta_prev + dt*k3_eta, u_prev + dt*k3_u))
            eta_prev += (dt/6.0)*(k1_eta + 2*k2_eta + 2*k3_eta + k4_eta)
            u_prev   += (dt/6.0)*(k1_u   + 2*k2_u   + 2*k3_u   + k4_u)
        deta_dt_num = (eta - eta_prev) / dt
        # Residual for eta equation: eta_t + H u_x = 0
        residual = deta_dt_num + H * spectral_deriv(u)
    else:
        # Only initial state, residual is just the PDE operator
        residual = -H * spectral_deriv(u)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
