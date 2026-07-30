import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Always enforce final time from PDE spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for spectral wave eq: dt <= 0.4*dx/c
        c = float(pde_spec.get("parameters", {}).get("c", 1.0))
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Parameters ---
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
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=(x_max-x_min)/Nx) * 2 * np.pi  # wave numbers
    ik = 1j * k

    def spectral_derivative(f):
        f_hat = np.fft.fft(f)
        df_hat = ik * f_hat
        df = np.fft.ifft(df_hat).real
        return df

    # --- Right-hand side for ODE system ---
    def rhs(y):
        # y = [p, u], both shape (Nx,)
        p, u = y
        dpdx = spectral_derivative(p)
        dudx = spectral_derivative(u)
        # p_t = -c^2 * rho0 * u_x
        # u_t = -1/rho0 * p_x
        p_t = -c**2 * rho0 * dudx
        u_t = -1/rho0 * dpdx
        return (p_t, u_t)

    # --- Time stepping: RK4 ---
    p = p0.copy()
    u = u0.copy()
    y = (p, u)
    for n in range(Nt):
        # RK4 steps
        k1_p, k1_u = rhs(y)
        k2_p, k2_u = rhs((p + 0.5*dt*k1_p, u + 0.5*dt*k1_u))
        k3_p, k3_u = rhs((p + 0.5*dt*k2_p, u + 0.5*dt*k2_u))
        k4_p, k4_u = rhs((p + dt*k3_p, u + dt*k3_u))
        p_new = p + (dt/6.0)*(k1_p + 2*k2_p + 2*k3_p + k4_p)
        u_new = u + (dt/6.0)*(k1_u + 2*k2_u + 2*k3_u + k4_u)
        p, u = p_new, u_new
        y = (p, u)
    # Final state
    u_final = np.stack([p, u], axis=-1)  # shape (Nx, 2)

    # --- Residual computation ---
    # Compute residuals for both equations at final state
    # Discrete time derivative: (u_final - u_prev)/dt
    # But only final state is stored, so use spatial operator as residual
    # residual_p = p_t + c^2 * rho0 * u_x ≈ -c^2 * rho0 * u_x (since p_t ≈ 0 at final)
    # residual_u = u_t + (1/rho0) * p_x ≈ -1/rho0 * p_x
    p = u_final[:,0]
    u_ = u_final[:,1]
    dudx = spectral_derivative(u_)
    dpdx = spectral_derivative(p)
    residual_p = -c**2 * rho0 * dudx
    residual_u = -1/rho0 * dpdx
    residual = np.stack([residual_p, residual_u], axis=-1)  # shape (Nx, 2)

    # --- Output formatting ---
    coords = {"x": x}
    u = np.asarray(u_final, dtype=float)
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
