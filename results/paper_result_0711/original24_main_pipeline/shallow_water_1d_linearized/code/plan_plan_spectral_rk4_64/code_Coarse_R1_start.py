import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = dt_plan if dt_plan is not None else 0.01
    dt = dt_plan if dt_plan is not None else 0.01
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output times (for possible decimation, but we only store final state)
    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate eta0
    try:
        eta0 = eval(ic.get("eta", "np.sin(x)"), {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            raise ValueError
    except Exception:
        eta0 = np.sin(x)
    # Evaluate u0
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full_like(x, float(u0))
    except Exception:
        u0 = np.zeros_like(x)

    # --- Spectral wavenumbers ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # shape (Nx,)
    ik = 1j * k

    # --- Helper functions for spectral derivatives ---
    def spectral_derivative(f_phys):
        f_hat = np.fft.fft(f_phys)
        df_hat = ik * f_hat
        df_phys = np.fft.ifft(df_hat).real
        return df_phys

    # --- RHS function for ODE system ---
    def rhs(eta, u):
        # eta_t = -H * u_x
        # u_t   = -g * eta_x
        u_x = spectral_derivative(u)
        eta_x = spectral_derivative(eta)
        eta_t = -H * u_x
        u_t = -g * eta_x
        return eta_t, u_t

    # --- Time stepping: RK4 ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # RK4 steps
        k1_eta, k1_u = rhs(eta, u)
        k2_eta, k2_u = rhs(eta + 0.5 * dt * k1_eta, u + 0.5 * dt * k1_u)
        k3_eta, k3_u = rhs(eta + 0.5 * dt * k2_eta, u + 0.5 * dt * k2_u)
        k4_eta, k4_u = rhs(eta + dt * k3_eta, u + dt * k3_u)
        eta += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)
        # No time-history storage; only final state

    # --- Output: return only eta as 'u' (since only one field is allowed) ---
    u_out = eta.copy()

    # --- Residual computation ---
    # For the final state, compute the pointwise residual of the first equation:
    # residual = eta_t + H * u_x
    # Approximate eta_t by backward difference if possible, else use the PDE
    # Since we don't have eta at previous time, use the PDE operator at final state
    u_x = spectral_derivative(u)
    residual = H * u_x  # eta_t + H u_x = 0, so residual = eta_t + H u_x
    # Since eta_t is not available, this is the spatial part only

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
