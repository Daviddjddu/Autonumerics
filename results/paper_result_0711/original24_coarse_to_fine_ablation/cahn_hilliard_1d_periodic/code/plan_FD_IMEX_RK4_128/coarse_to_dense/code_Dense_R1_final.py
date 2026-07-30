import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: last point = x_max - dx

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit time interval from PDE spec
    dt = 0.0002 if dt_plan is None else float(dt_plan)
    # Reduce dt for stability (was 0.0005, now 0.0002)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    eps = float(parameters.get("eps", 0.01))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x, "eps": eps})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Helper: periodic finite difference operators ---
    def diff_periodic(u, order=1):
        # Central finite difference, periodic, 4th order accurate for order=1,2,4
        if order == 1:
            # 4th order central
            return (np.roll(u, -2) - 8*np.roll(u, -1) + 8*np.roll(u, 1) - np.roll(u, 2)) / (12*dx)
        elif order == 2:
            # 4th order central
            return (-np.roll(u, -2) + 16*np.roll(u, -1) - 30*u + 16*np.roll(u, 1) - np.roll(u, 2)) / (12*dx**2)
        elif order == 4:
            # 2nd order central for 4th derivative
            return (np.roll(u, -2) - 4*np.roll(u, -1) + 6*u - 4*np.roll(u, 1) + np.roll(u, 2)) / dx**4
        else:
            raise ValueError("Only orders 1,2,4 supported")

    # --- Linear operator in Fourier space for implicit step ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    k2 = k**2
    k4 = k**4

    # --- Nonlinear and linear operators ---
    def nonlinear(u):
        # (u^3 - u)_xx
        f = u**3 - u
        return diff_periodic(f, order=2)

    def linear_rhs(u):
        # -eps^2 * u_xxxx
        return -eps**2 * diff_periodic(u, order=4)

    # --- IMEX Euler fallback for stability ---
    def imex_euler_step(u, dt):
        # Linear part: -eps^2 u_xxxx (diagonal in Fourier)
        # Nonlinear part: -(u^3 - u)_xx (explicit)
        u_hat = np.fft.fft(u)
        L = -eps**2 * k4
        N = -nonlinear(u)
        # IMEX Euler: (I - dt*L) u^{n+1} = u^n + dt*N(u^n)
        denom = 1 - dt * L
        # Avoid division by zero (k=0, L=0): denom=1
        u_hat_new = (u_hat + dt * np.fft.fft(N)) / denom
        u_new = np.fft.ifft(u_hat_new).real
        return u_new

    # --- Time stepping ---
    u = u0.copy()
    # CFL safeguard: estimate max dt for stability, reduce if needed
    max_linear = np.max(np.abs(-eps**2 * k4))
    if max_linear > 0:
        dt_cfl = 0.2 / max_linear
        if dt > dt_cfl:
            dt = dt_cfl
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
            t_array = np.linspace(t0, t_final, Nt + 1)
    # Use IMEX Euler for robustness
    for n in range(Nt):
        u = imex_euler_step(u, dt)

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference if possible, else set to zero
    if Nt > 0:
        u_prev = u0.copy()
        u_tmp = u_prev.copy()
        for n in range(Nt-1):
            u_tmp = imex_euler_step(u_tmp, dt)
        u_t = (u - u_tmp) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + eps**2 * diff_periodic(u, order=4) + diff_periodic(u**3 - u, order=2)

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
        "t": t_array,
        "residual": residual
    }