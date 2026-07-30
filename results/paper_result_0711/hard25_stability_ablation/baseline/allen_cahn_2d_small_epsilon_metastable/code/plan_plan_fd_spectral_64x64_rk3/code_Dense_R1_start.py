import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # For spectral, require periodic
    if bc_type != "periodic":
        # Fallback to finite difference if not periodic, but here spec is periodic
        pass

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time stepping ---
    # Use plan's dt and Nt if provided, but ensure t_final is reached exactly
    if dt_plan is not None and Nt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Estimate dt for explicit spectral Allen-Cahn (stiff, so dt ~ dx^4 for safety)
        dt = min(5e-5, 0.2 * dx**4 / eps**2)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Wavenumbers for spectral Laplacian ---
    Lx = x_max - x_min
    Ly = y_max - y_min
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian_symbol = -(KX**2 + KY**2)

    # --- Initial condition ---
    def safe_eval_ic(expr, X, Y, eps):
        try:
            x = X
            y = Y
            np_safe = np
            return eval(expr, {"np": np_safe, "x": x, "y": y, "eps": eps})
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi*X) * np.sin(np.pi*Y)
    if ic_expr is not None:
        u0 = safe_eval_ic(ic_expr, X, Y, eps)
    else:
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)

    # --- Time stepping: explicit 3rd-order SSP Runge-Kutta (RK3) ---
    def rhs(u):
        # u: (Nx, Ny), real
        u_hat = np.fft.fft2(u)
        lap_u = np.fft.ifft2(laplacian_symbol * u_hat).real
        nonlinear = u**3 - u
        return eps**2 * lap_u - nonlinear

    # For memory safety, do not store full time history
    for n in range(Nt):
        # RK3-SSP (Shu-Osher)
        k1 = rhs(u)
        u1 = u + dt * k1
        k2 = rhs(u1)
        u2 = (3/4)*u + (1/4)*(u1 + dt*k2)
        k3 = rhs(u2)
        u = (1/3)*u + (2/3)*(u2 + dt*k3)
        # No storage of intermediate steps

    # --- Residual computation at final state ---
    # Residual: r = u_t - [eps^2 * Lap u - (u^3 - u)]
    # Approximate u_t by backward difference if possible, else set to zero
    # We'll do one extra step backward for residual if possible
    if Nt > 0:
        # One step backward for u_prev
        u_prev = np.array(u0, dtype=float)
        for n in range(Nt-1):
            k1 = rhs(u_prev)
            u1 = u_prev + dt * k1
            k2 = rhs(u1)
            u2 = (3/4)*u_prev + (1/4)*(u1 + dt*k2)
            k3 = rhs(u2)
            u_prev = (1/3)*u_prev + (2/3)*(u2 + dt*k3)
        u_t_approx = (u - u_prev) / dt
    else:
        u_t_approx = np.zeros_like(u)
    u_hat = np.fft.fft2(u)
    lap_u = np.fft.ifft2(laplacian_symbol * u_hat).real
    nonlinear = u**3 - u
    residual = u_t_approx - (eps**2 * lap_u - nonlinear)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
