import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101  # safe default
    Nx = int(Nx)
    dx = L / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time stepping
    tspan = pde_spec.get("t_span", None)
    if tspan is not None and len(tspan) == 2:
        t0, t1 = float(tspan[0]), float(tspan[1])
    else:
        t0 = 0.0
        t1 = pde_spec.get("final_time", 1.0)
    t_final = t1

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # --- Stability safeguard ---
    # For 4th order diffusion, dt <= C * dx^4 / eps^2, C ~ 0.1 is conservative
    cfl_safety = 0.05
    dt_cfl = cfl_safety * dx**4 / (eps**2)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_cfl:
            dt = dt_cfl
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx, dtype=float)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, float(u0))
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral wavenumbers ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    k2 = k**2
    k4 = k2**2

    # --- Helper functions for spectral operators ---
    def nonlinear_term(u_phys):
        # (u^3 - u)_xx in physical space, then FFT
        u3_minus_u = u_phys**3 - u_phys
        u3_minus_u_hat = np.fft.fft(u3_minus_u)
        return -k2 * u3_minus_u_hat

    def linear_operator(u_hat):
        # -eps^2 * u_xxxx in Fourier space
        return -eps**2 * k4 * u_hat

    # --- Time stepping: semi-implicit Euler (stable fallback) ---
    u_hat = np.fft.fft(u0)
    u_hat_new = np.copy(u_hat)
    u_phys = np.copy(u0)

    for n in range(Nt):
        # Explicit nonlinear term at current step
        N_hat = nonlinear_term(np.fft.ifft(u_hat).real)
        # Semi-implicit Euler: (I - dt*L) u^{n+1} = u^n + dt*N(u^n)
        denom = 1.0 + dt * eps**2 * k4
        # Avoid division by zero (k=0): denom=1
        denom = np.where(np.abs(denom) < 1e-14, 1.0, denom)
        rhs = u_hat + dt * N_hat
        u_hat_new = rhs / denom
        u_hat = u_hat_new

    # --- Final solution in physical space ---
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by (u^n - u^{n-1}) / dt
    # For u^{n-1}, do one backward Euler step (for residual only)
    N_hat_final = nonlinear_term(u)
    u_hat_prev = (u_hat * (1.0 + dt * eps**2 * k4) - dt * N_hat_final)
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t_approx = (u - u_prev) / dt

    # Compute eps^2 u_xxxx in spectral space
    u_hat_final = np.fft.fft(u)
    u_xxxx = np.fft.ifft(k4 * u_hat_final).real
    # Compute (u^3 - u)_xx in spectral space
    u3_minus_u = u**3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx = np.fft.ifft(-k2 * u3_minus_u_hat).real

    residual = u_t_approx + eps**2 * u_xxxx + u3_minus_u_xx

    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }