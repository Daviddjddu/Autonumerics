import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    if Nx is None:
        Nx = 200
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.1])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Always enforce final time from pde_spec if present
    t_final = pde_spec.get("final_time", t_final)
    # Compute dt and Nt so that t_final is reached exactly
    if dt_plan is not None:
        Nt = int(np.round((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.0005
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx, dtype=float)
    safe_dict = {"np": np, "x": x, "eps": eps}
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, 0.0)
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)
    # --- Helper functions for periodic finite differences ---
    def D2(u):
        # 2nd derivative, 4th-order central, periodic
        return (-np.roll(u, 2) + 16*np.roll(u, 1) - 30*u + 16*np.roll(u, -1) - np.roll(u, -2)) / (12*dx**2)
    def D4(u):
        # 4th derivative, 4th-order central, periodic
        return (np.roll(u, 2) - 4*np.roll(u, 1) + 6*u - 4*np.roll(u, -1) + np.roll(u, -2)) / (dx**4)
    def D2_simple(u):
        # 2nd derivative, 2nd-order central, periodic
        return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2
    # --- Precompute linear operator in Fourier space for efficiency ---
    # Since the problem is periodic, we can use FFT for the implicit linear solve
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k**2
    k4 = k2**2
    # --- Time stepping: BDF2 semi-implicit ---
    u_nm2 = None  # u^{n-2}
    u_nm1 = u0.copy()  # u^{n-1}
    u = u0.copy()      # u^{n}
    t_array = np.linspace(t0, t_final, Nt+1)
    # For BDF2, need first step with backward Euler (BDF1)
    # Precompute denominators for BDF2
    # BDF2: (3u^{n+1} - 4u^n + u^{n-1})/(2dt) = RHS
    # Linear part: -eps^2 u_xxxx, treat implicitly
    # Nonlinear part: -((u^3 - u)_xx), treat explicitly
    # For FFT, the linear operator is diagonal in Fourier space
    # Linear operator: -eps^2 * D4(u)
    # In Fourier: -eps^2 * (ik)^4 * u_hat = -eps^2 * k^4 * u_hat
    # So, for BDF2:
    # (3/(2dt) + eps^2 * k^4) * u_hat^{n+1} = nonlinear_hat + (4/(2dt)) * u_hat^n - (1/(2dt)) * u_hat^{n-1}
    # For first step, use backward Euler:
    # (1/dt + eps^2 * k^4) * u_hat^{1} = nonlinear_hat^0 + (1/dt) * u_hat^0
    # --- Time stepping loop ---
    # Only store final state
    for n in range(Nt):
        t_n = t0 + n*dt
        if n == 0:
            # First step: backward Euler
            u_hat0 = np.fft.fft(u_nm1)
            # Nonlinear term: -(u^3 - u)_xx, treat explicitly
            f_nl = u_nm1**3 - u_nm1
            f_nl_xx = D2(f_nl)
            rhs = -f_nl_xx
            rhs_hat = np.fft.fft(rhs)
            denom = (1.0/dt) + eps**2 * k4
            numer = rhs_hat + (1.0/dt) * u_hat0
            u_hat1 = numer / denom
            u = np.fft.ifft(u_hat1).real
            u_nm2 = u_nm1.copy()
            u_nm1 = u.copy()
        else:
            # BDF2 step
            u_hat_nm1 = np.fft.fft(u_nm1)
            u_hat_nm2 = np.fft.fft(u_nm2)
            # Nonlinear term at n: -(u^3 - u)_xx
            f_nl_n = u_nm1**3 - u_nm1
            f_nl_n_xx = D2(f_nl_n)
            rhs_n = -f_nl_n_xx
            rhs_hat_n = np.fft.fft(rhs_n)
            # Nonlinear term at n-1: -(u^3 - u)_xx
            f_nl_nm1 = u_nm2**3 - u_nm2
            f_nl_nm1_xx = D2(f_nl_nm1)
            rhs_nm1 = -f_nl_nm1_xx
            rhs_hat_nm1 = np.fft.fft(rhs_nm1)
            # BDF2 coefficients
            denom = (3.0/(2*dt)) + eps**2 * k4
            numer = rhs_hat_n * 2 - rhs_hat_nm1 + (4.0/(2*dt)) * u_hat_nm1 - (1.0/(2*dt)) * u_hat_nm2
            u_hat_np1 = numer / denom
            u = np.fft.ifft(u_hat_np1).real
            u_nm2 = u_nm1.copy()
            u_nm1 = u.copy()
    # --- Residual computation ---
    # At final state u, compute discrete residual of PDE:
    # u_t ≈ (u - u_nm1)/dt (backward difference)
    # residual = u_t + eps^2 * u_xxxx + (u^3 - u)_xx
    # Use 4th-order finite difference for D4, D2
    u_t_approx = (u - u_nm1) / dt
    u_xxxx = D4(u)
    f_nl = u**3 - u
    f_nl_xx = D2(f_nl)
    residual = u_t_approx + eps**2 * u_xxxx + f_nl_xx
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
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
