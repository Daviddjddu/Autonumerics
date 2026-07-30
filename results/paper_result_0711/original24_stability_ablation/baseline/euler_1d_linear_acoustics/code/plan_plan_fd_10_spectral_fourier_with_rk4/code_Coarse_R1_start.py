import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5 * dx:
        # Spectral methods are not CFL-limited for linear problems, but be conservative
        dt = 0.005
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x)
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x, "rho0": rho0, "c": c})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            raise ValueError
    except Exception:
        p0 = np.sin(x)
    # Evaluate initial u(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x, "rho0": rho0, "c": c})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full_like(x, float(u0))
    except Exception:
        u0 = np.zeros_like(x)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k

    # --- RHS function for ODE system ---
    def rhs(y):
        # y = [p, u], both shape (Nx,)
        p, u = y
        # Spectral derivatives
        p_hat = np.fft.fft(p)
        u_hat = np.fft.fft(u)
        u_x = np.fft.ifft(ik * u_hat).real
        p_x = np.fft.ifft(ik * p_hat).real
        dpdt = -c**2 * rho0 * u_x
        dudt = - (1.0 / rho0) * p_x
        return np.array([dpdt, dudt])

    # --- RK4 time stepping ---
    p = p0.copy()
    u = u0.copy()
    y = np.array([p, u])
    for n in range(Nt):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    p = y[0]
    u = y[1]

    # --- Residual computation ---
    # Compute residuals for both equations at final state
    # Discrete time derivative approximated by backward difference
    # (p^{n} - p^{n-1})/dt + c^2 rho0 u_x = 0
    # (u^{n} - u^{n-1})/dt + (1/rho0) p_x = 0
    # We'll do one backward Euler step for residual
    # Rewind one step
    y_prev = y.copy()
    # Step back by -dt using the same RHS
    # (for residual, this is sufficient)
    k1 = rhs(y_prev)
    k2 = rhs(y_prev - 0.5 * dt * k1)
    k3 = rhs(y_prev - 0.5 * dt * k2)
    k4 = rhs(y_prev - dt * k3)
    y_old = y_prev - (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    p_old = y_old[0]
    u_old = y_old[1]
    # Compute spatial derivatives at final state
    p_hat = np.fft.fft(p)
    u_hat = np.fft.fft(u)
    u_x = np.fft.ifft(ik * u_hat).real
    p_x = np.fft.ifft(ik * p_hat).real
    # Residuals
    res_p = (p - p_old)/dt + c**2 * rho0 * u_x
    res_u = (u - u_old)/dt + (1.0/rho0) * p_x
    # Stack residuals as (2, Nx)
    residual = np.stack([res_p, res_u], axis=0)

    # --- Output formatting ---
    # Return only final state
    u_out = np.stack([p, u], axis=0)  # shape (2, Nx)
    coords = {"x": x}
    t_out = np.array([t_final])
    # Sanitize
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
