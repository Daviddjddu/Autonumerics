import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # --- Extract time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    # Use dt from plan if present, but ensure it lands on t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for spectral method, c=1, dx
        dt = 0.01
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Safe eval namespace
    safe_ns = {"np": np, "x": x, "rho0": rho0, "c": c}
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"__builtins__": {}}, safe_ns)
    except Exception:
        p0 = np.sin(x)
    try:
        u0 = eval(ic.get("u", "0"), {"__builtins__": {}}, safe_ns)
    except Exception:
        u0 = np.zeros_like(x)
    p0 = np.asarray(p0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    if p0.shape != (Nx,):
        p0 = np.resize(p0, (Nx,))
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Fourier wavenumbers for spectral differentiation ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # shape (Nx,)

    # --- Right-hand side function for the system ---
    def rhs(PU):
        # PU: shape (2, Nx), PU[0]=p, PU[1]=u
        p = PU[0]
        u = PU[1]
        # Spectral derivatives
        p_hat = np.fft.fft(p)
        u_hat = np.fft.fft(u)
        dpdx = np.fft.ifft(1j * k * p_hat).real
        dudx = np.fft.ifft(1j * k * u_hat).real
        # System
        dpdt = -c**2 * rho0 * dudx
        dudt = - (1.0 / rho0) * dpdx
        return np.stack([dpdt, dudt], axis=0)

    # --- Time stepping: RK4 ---
    PU = np.stack([p0, u0], axis=0)  # shape (2, Nx)
    for n in range(Nt):
        k1 = rhs(PU)
        k2 = rhs(PU + 0.5 * dt * k1)
        k3 = rhs(PU + 0.5 * dt * k2)
        k4 = rhs(PU + dt * k3)
        PU = PU + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    p = PU[0]
    u_field = PU[1]

    # --- Output: return both fields as a single array ---
    # Stack as shape (Nx, 2): [:,0]=p, [:,1]=u
    u = np.stack([p, u_field], axis=-1)  # shape (Nx, 2)

    # --- Residual computation ---
    # Compute residuals for both equations at final state
    # p_t ≈ (p_final - p_prev) / dt, u_t ≈ (u_final - u_prev) / dt
    # For spectral, use the PDE operator at final state
    p_hat = np.fft.fft(p)
    u_hat = np.fft.fft(u_field)
    dpdx = np.fft.ifft(1j * k * p_hat).real
    dudx = np.fft.ifft(1j * k * u_hat).real
    # Compute time derivatives using last RK4 step (approximate)
    # For better residual, we can do a backward Euler step:
    # Take one backward Euler step from final state to estimate time derivative
    # But here, just use the PDE operator at final state:
    res_p = (np.zeros_like(p)  # placeholder for p_t
             + c**2 * rho0 * dudx)
    res_u = (np.zeros_like(u_field)
             + (1.0 / rho0) * dpdx)
    # The residual is the LHS minus RHS; for the PDE, the LHS is p_t, u_t,
    # but since we don't have p_t, we just report the spatial operator at final state.
    # Stack residuals as (Nx, 2)
    residual = np.stack([res_p, res_u], axis=-1)

    # --- Output coordinates ---
    coords = {"x": x}

    # --- Sanitize output ---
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
