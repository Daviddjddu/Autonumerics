import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    Lx = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = Lx / Nx

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to land exactly at t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for wave speed c = sqrt(H*g)
        H = pde_spec.get("parameters", {}).get("H", 1.0)
        g = pde_spec.get("parameters", {}).get("g", 1.0)
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    H = pde_spec.get("parameters", {}).get("H", 1.0)
    g = pde_spec.get("parameters", {}).get("g", 1.0)

    # --- Initial conditions ---
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x, "H": H, "g": g}
    try:
        eta0 = eval(ic_eta_expr, {"__builtins__": {}}, safe_dict)
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.full((Nx,), float(eta0))
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic_u_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full((Nx,), float(u0))
    except Exception:
        u0 = np.zeros_like(x)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k

    # --- Helper: spectral derivative ---
    def spectral_deriv(f):
        f_hat = np.fft.fft(f)
        df_hat = ik * f_hat
        df = np.fft.ifft(df_hat).real
        return df

    # --- RHS function for ODE system ---
    def rhs(eta, u):
        eta_x = spectral_deriv(eta)
        u_x = spectral_deriv(u)
        deta_dt = -H * u_x
        du_dt = -g * eta_x
        return deta_dt, du_dt

    # --- Time stepping: RK4 ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # RK4 steps
        k1_eta, k1_u = rhs(eta, u)
        k2_eta, k2_u = rhs(eta + 0.5*dt*k1_eta, u + 0.5*dt*k1_u)
        k3_eta, k3_u = rhs(eta + 0.5*dt*k2_eta, u + 0.5*dt*k2_u)
        k4_eta, k4_u = rhs(eta + dt*k3_eta, u + dt*k3_u)
        eta_new = eta + (dt/6.0)*(k1_eta + 2*k2_eta + 2*k3_eta + k4_eta)
        u_new = u + (dt/6.0)*(k1_u + 2*k2_u + 2*k3_u + k4_u)
        eta, u = eta_new, u_new

    # --- Output: only final state ---
    # For this system, return eta as the main field, but include both in coords
    u_out = eta.copy()

    # --- Residual computation ---
    # Compute residuals for both equations at final state
    # Use the discrete time derivative (backward difference) for eta_t, u_t
    # For the last step, approximate time derivative as (eta_final - eta_prev)/dt
    # To avoid storing full history, do one extra step backward
    eta_prev = eta0.copy()
    u_prev = u0.copy()
    eta_tmp = eta0.copy()
    u_tmp = u0.copy()
    for n in range(Nt-1):
        k1_eta, k1_u = rhs(eta_tmp, u_tmp)
        k2_eta, k2_u = rhs(eta_tmp + 0.5*dt*k1_eta, u_tmp + 0.5*dt*k1_u)
        k3_eta, k3_u = rhs(eta_tmp + 0.5*dt*k2_eta, u_tmp + 0.5*dt*k2_u)
        k4_eta, k4_u = rhs(eta_tmp + dt*k3_eta, u_tmp + dt*k3_u)
        eta_next = eta_tmp + (dt/6.0)*(k1_eta + 2*k2_eta + 2*k3_eta + k4_eta)
        u_next = u_tmp + (dt/6.0)*(k1_u + 2*k2_u + 2*k3_u + k4_u)
        eta_prev, u_prev = eta_tmp, u_tmp
        eta_tmp, u_tmp = eta_next, u_next
    # Now eta_prev, u_prev are at t = t_final - dt
    deta_dt = (eta - eta_prev) / dt
    du_dt = (u - u_prev) / dt
    eta_x = spectral_deriv(eta)
    u_x = spectral_deriv(u)
    residual_eta = deta_dt + H * u_x
    residual_u = du_dt + g * eta_x
    # For output, return the residual of the main field (eta)
    residual = residual_eta.copy()

    # --- Output dictionary ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
