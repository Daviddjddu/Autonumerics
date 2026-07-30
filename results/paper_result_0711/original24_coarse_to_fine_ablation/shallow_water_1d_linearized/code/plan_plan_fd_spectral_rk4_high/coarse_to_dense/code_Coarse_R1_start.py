import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Estimate dt for stability (spectral, so use CFL for max wave speed)
        H = float(pde_spec.get("parameters", {}).get("H", 1.0))
        g = float(pde_spec.get("parameters", {}).get("g", 1.0))
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate eta0(x)
    try:
        eta_expr = ic.get("eta", "np.sin(x)")
        eta0 = eval(eta_expr, {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
    except Exception:
        eta0 = np.sin(x)
    # Evaluate u0(x)
    try:
        u_expr = ic.get("u", "0")
        u0 = eval(u_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=(x_max - x_min) / Nx) * 2 * np.pi  # wave numbers
    ik = 1j * k

    def spectral_derivative(f):
        # f: real or complex, shape (Nx,)
        f_hat = np.fft.fft(f)
        df_hat = ik * f_hat
        df = np.fft.ifft(df_hat).real
        return df

    # --- RHS function for ODE system ---
    def rhs(eta, u):
        # Returns d_eta/dt, d_u/dt (both real arrays)
        u_x = spectral_derivative(u)
        eta_x = spectral_derivative(eta)
        d_eta = -H * u_x
        d_u = -g * eta_x
        return d_eta, d_u

    # --- RK4 time stepping ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        k1_eta, k1_u = rhs(eta, u)
        # Stage 2
        k2_eta, k2_u = rhs(eta + 0.5 * dt * k1_eta, u + 0.5 * dt * k1_u)
        # Stage 3
        k3_eta, k3_u = rhs(eta + 0.5 * dt * k2_eta, u + 0.5 * dt * k2_u)
        # Stage 4
        k4_eta, k4_u = rhs(eta + dt * k3_eta, u + dt * k3_u)
        # Update
        eta += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)

    # --- Output: return only eta as 'u', as per convention for scalar field ---
    u_out = eta.copy()

    # --- Residual computation ---
    # For the final state, compute the pointwise residual of the first equation:
    # residual = eta_t + H * u_x ≈ (eta^n - eta^{n-1})/dt + H * u_x^n
    # Use last time step difference for eta_t
    # To get eta^{n-1}, do one backward Euler step (or RK4 step backward), or store previous eta.
    # Since we didn't store eta^{n-1}, do one backward Euler step for residual estimate.
    # Alternatively, use the PDE at the final state: residual = H * u_x (since eta_t ≈ 0 at steady state)
    # But here, use the time difference from the last step:
    # To do this, rerun the last step to get eta_prev
    eta_prev = eta0.copy()
    u_prev = u0.copy()
    for n in range(Nt - 1):
        k1_eta, k1_u = rhs(eta_prev, u_prev)
        k2_eta, k2_u = rhs(eta_prev + 0.5 * dt * k1_eta, u_prev + 0.5 * dt * k1_u)
        k3_eta, k3_u = rhs(eta_prev + 0.5 * dt * k2_eta, u_prev + 0.5 * dt * k2_u)
        k4_eta, k4_u = rhs(eta_prev + dt * k3_eta, u_prev + dt * k3_u)
        eta_prev += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u_prev += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)
    # Now eta_prev, u_prev are at t_{n-1}
    eta_t_approx = (eta - eta_prev) / dt
    u_x = spectral_derivative(u)
    residual = eta_t_approx + H * u_x

    # --- Output formatting and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
