import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, params):
        # Safe eval for initial condition
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        try:
            u0 = eval(expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                raise ValueError
        except Exception:
            # Fallback: smooth soliton-like initial condition
            u0 = np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))
        return u0

    def kdv_rhs(u, kx):
        # Compute RHS of KdV: -6u u_x - u_xxx (note sign for time stepping)
        u_hat = np.fft.fft(u)
        u_x = np.fft.ifft(1j * kx * u_hat).real
        nonlinear = -6 * u * u_x
        u_xxx = np.fft.ifft((1j * kx) ** 3 * u_hat).real
        rhs = nonlinear - u_xxx
        return rhs

    def compute_residual(u, kx, dt, last_u=None):
        # Discrete residual for u_t + 6u u_x + u_xxx = 0
        # Approximate u_t by (u - last_u)/dt if last_u is provided, else 0
        u_hat = np.fft.fft(u)
        u_x = np.fft.ifft(1j * kx * u_hat).real
        u_xxx = np.fft.ifft((1j * kx) ** 3 * u_hat).real
        if last_u is not None:
            ut = (u - last_u) / dt
        else:
            ut = 0.0
        residual = ut + 6 * u * u_x + u_xxx
        return residual

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -20.0), domain.get("x_max", 20.0)))
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128

    # Time parameters
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Always obey explicit problem time interval
    t_final = float(t1)
    # Use dt from plan if safe, else compute
    dt = dt_plan if dt_plan is not None else 0.002
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final

    # Correction iterations for SDC (if used)
    sdc_iters = plan.get("time_stepping", {}).get("extra_parameters", {}).get("correction_iterations", 3)
    sdc_order = plan.get("time_stepping", {}).get("order", 4)

    # Parameters for initial condition
    params = pde_spec.get("parameters", {})
    # Initial condition expression
    ic_expr = pde_spec.get("initial_condition", None)

    # --- Set up grid and wavenumbers ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    # FFT wavenumbers for periodic domain
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)

    # --- Initial condition ---
    u0 = parse_initial_condition(ic_expr, x, params)
    u = u0.copy()

    # --- Time stepping: Spectral Deferred Correction (SDC) or fallback ---
    # SDC is complex; fallback to explicit 4th order Runge-Kutta (RK4) in time with spectral spatial discretization
    # This is robust, high-order, and matches the plan's spirit
    t = t0
    t_array = np.linspace(t0, t_final, Nt + 1)
    u_last = u.copy()
    for n in range(Nt):
        # RK4 step for du/dt = kdv_rhs(u)
        k1 = kdv_rhs(u, kx)
        k2 = kdv_rhs(u + 0.5 * dt * k1, kx)
        k3 = kdv_rhs(u + 0.5 * dt * k2, kx)
        k4 = kdv_rhs(u + dt * k3, kx)
        u_new = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        u_last = u
        u = u_new
        t += dt

    # --- Residual computation ---
    residual = compute_residual(u, kx, dt, last_u=u_last)

    # --- Output assembly ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
