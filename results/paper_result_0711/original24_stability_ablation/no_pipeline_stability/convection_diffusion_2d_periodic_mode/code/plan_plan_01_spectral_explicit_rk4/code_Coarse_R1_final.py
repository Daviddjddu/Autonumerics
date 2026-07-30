import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    Lx = x_max - x_min
    Ly = y_max - y_min

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Use dt from plan if present, else compute a safe dt
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for convection-diffusion
        params = pde_spec.get("parameters", {})
        c_x = abs(params.get("c_x", 1.0))
        c_y = abs(params.get("c_y", 1.0))
        nu = abs(params.get("nu", 0.01))
        max_c = max(c_x, c_y, 1e-8)
        dt_adv = 0.4 * min(dx, dy) / max_c
        dt_diff = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
        dt = min(dt_adv, dt_diff, 0.001)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.4))
    c_y = float(params.get("c_y", 0.1))
    nu = float(params.get("nu", 0.01))

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            u0 = np.sin(2*np.pi*X) * np.cos(2*np.pi*Y)
    else:
        u0 = np.sin(2*np.pi*X) * np.cos(2*np.pi*Y)
    u = np.array(u0, dtype=float)

    # --- Spectral wavenumbers ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # --- Helper: right-hand side in spectral space ---
    def rhs(u_phys):
        u_hat = np.fft.fft2(u_phys)
        # Compute derivatives in spectral space
        u_x_hat = 1j * KX * u_hat
        u_y_hat = 1j * KY * u_hat
        u_xx_hat = -KX**2 * u_hat
        u_yy_hat = -KY**2 * u_hat
        # Transform back to physical space
        u_x = np.fft.ifft2(u_x_hat).real
        u_y = np.fft.ifft2(u_y_hat).real
        u_xx = np.fft.ifft2(u_xx_hat).real
        u_yy = np.fft.ifft2(u_yy_hat).real
        return -c_x * u_x - c_y * u_y + nu * (u_xx + u_yy)

    # --- Time stepping: RK4 ---
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    # --- Residual computation at final state ---
    # Compute u_t ≈ (u_final - u_prev) / dt
    # For residual, use the PDE: res = u_t + c_x u_x + c_y u_y - nu(u_xx + u_yy)
    # We'll do a single backward Euler step for u_t
    # Recompute u_prev by stepping back one dt
    u_prev = u - (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    u_t = (u - u_prev) / dt
    u_hat = np.fft.fft2(u)
    u_x_hat = 1j * KX * u_hat
    u_y_hat = 1j * KY * u_hat
    u_xx_hat = -KX**2 * u_hat
    u_yy_hat = -KY**2 * u_hat
    u_x = np.fft.ifft2(u_x_hat).real
    u_y = np.fft.ifft2(u_y_hat).real
    u_xx = np.fft.ifft2(u_xx_hat).real
    u_yy = np.fft.ifft2(u_yy_hat).real
    residual = u_t + c_x * u_x + c_y * u_y - nu * (u_xx + u_yy)

    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
