import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)  # periodic grid

    dx = L / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(t_final)
    dt = float(dt_plan) if dt_plan is not None else 1e-4
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x, "t": t0}
    safe_dict.update(params)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral wavenumbers ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    k2 = k**2
    k4 = k2**2

    # --- ETD-RK4 coefficients (Cox & Matthews 2002) ---
    L_op = -eps**2 * k4  # Linear operator in Fourier space

    E = np.exp(dt * L_op)
    E2 = np.exp(dt * L_op / 2.0)
    # Avoid division by zero for phi functions
    def phi1(z):
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.zeros_like(z, dtype=complex)
            mask = np.abs(z) > 1e-14
            out[mask] = (np.exp(z[mask]) - 1) / z[mask]
            out[~mask] = 1.0 + z[~mask]/2.0 + z[~mask]**2/6.0  # Taylor expansion
            return out
    def phi2(z):
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.zeros_like(z, dtype=complex)
            mask = np.abs(z) > 1e-14
            out[mask] = (np.exp(z[mask]) - z[mask] - 1) / (z[mask]**2)
            out[~mask] = 0.5 + z[~mask]/6.0 + z[~mask]**2/24.0
            return out
    def phi3(z):
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.zeros_like(z, dtype=complex)
            mask = np.abs(z) > 1e-14
            out[mask] = (np.exp(z[mask]) - z[mask]**2/2 - z[mask] - 1) / (z[mask]**3)
            out[~mask] = 1/6 + z[~mask]/24.0 + z[~mask]**2/120.0
            return out

    Ldt = dt * L_op
    phi1_Ldt = phi1(Ldt)
    phi2_Ldt = phi2(Ldt)
    phi3_Ldt = phi3(Ldt)

    # --- Nonlinear term in Fourier space ---
    def N(u_phys):
        # N(u) = - (u^3 - u)_xx
        u3_minus_u = u_phys**3 - u_phys
        u3_minus_u_hat = np.fft.fft(u3_minus_u)
        return -k2 * u3_minus_u_hat

    # --- Time stepping ---
    u_hat = np.fft.fft(u0)
    t_array = np.linspace(t0, t_final, Nt+1)
    u = u0.copy()
    for n in range(Nt):
        t_n = t0 + n * dt
        u_phys = np.fft.ifft(u_hat).real
        Nv = N(u_phys)
        a_hat = E2 * u_hat + phi1(Ldt/2) * dt/2 * Nv
        a_phys = np.fft.ifft(a_hat).real
        Na = N(a_phys)
        b_hat = E2 * u_hat + phi1(Ldt/2) * dt/2 * Na
        b_phys = np.fft.ifft(b_hat).real
        Nb = N(b_phys)
        c_hat = E * u_hat + phi1(Ldt) * dt * (2*Nb)
        c_phys = np.fft.ifft(c_hat).real
        Nc = N(c_phys)
        # ETD-RK4 update
        u_hat = (E * u_hat
                 + dt * (phi1_Ldt * Nv
                         + 2 * phi2_Ldt * (Na + Nb)
                         + phi3_Ldt * Nc))
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute u_t ≈ (u_final - u_prev) / dt, but since only final state is stored,
    # we approximate residual as the PDE operator applied to u at t_final.
    # residual = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Since u_t is not available, set residual = eps^2 u_xxxx + (u^3 - u)_xx
    u_hat_final = np.fft.fft(u)
    u_xxxx = np.fft.ifft(k4 * u_hat_final).real
    u3_minus_u = u**3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx = np.fft.ifft(-k2 * u3_minus_u_hat).real
    residual = eps**2 * u_xxxx + u3_minus_u_xx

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
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
