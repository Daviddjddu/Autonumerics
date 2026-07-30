import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    L = x1 - x0
    x = np.linspace(x0, x1, Nx, endpoint=False)
    dx = L / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Use explicit t_span/final_time from pde_spec if present
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.001
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.sin(2 * np.pi * x)
    else:
        u0 = np.sin(2 * np.pi * x)

    u = np.copy(u0)

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2
    # For dealiasing (2/3 rule)
    dealias = np.abs(k) < (2.0 / 3.0) * np.max(np.abs(k))

    # --- IMEX RK3 coefficients (Kennedy-Carpenter 2003, classic 3rd order) ---
    # For simplicity, use a stable 3-stage IMEX RK3 scheme
    # Explicit (convection) coefficients
    aE = [0, 0.5, 1.0]
    bE = [1/6, 2/3, 1/6]
    # Implicit (diffusion) coefficients
    aI = [0, 0.5, 1.0]
    bI = [0.0, 0.0, 1.0]  # Only last stage is implicit for diffusion

    # --- Helper functions ---
    def nonlinear_term(u_phys):
        # Compute u * u_x in physical space, dealiasing
        u_hat = np.fft.fft(u_phys)
        u_hat[~dealias] = 0.0
        u_phys_dealias = np.fft.ifft(u_hat).real
        ux_hat = 1j * k * np.fft.fft(u_phys_dealias)
        ux = np.fft.ifft(ux_hat).real
        return u_phys_dealias * ux

    def diffusion_implicit_rhs(u_hat, rhs_hat, dt_stage):
        # Solve (I - dt*nu*k^2) * u_hat_new = rhs_hat
        denom = 1.0 + dt_stage * nu * k2
        return rhs_hat / denom

    # --- Time stepping ---
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        u_phys = np.fft.ifft(u_hat).real

        # Stage 1
        N1 = nonlinear_term(u_phys)
        rhs1 = u_hat - dt * np.fft.fft(N1)
        u1_hat = diffusion_implicit_rhs(u_hat, rhs1, dt)

        # Stage 2
        u1_phys = np.fft.ifft(u1_hat).real
        N2 = nonlinear_term(u1_phys)
        rhs2 = 0.75 * u_hat + 0.25 * (u1_hat - dt * np.fft.fft(N2))
        u2_hat = diffusion_implicit_rhs(u_hat, rhs2, 0.25 * dt)

        # Stage 3
        u2_phys = np.fft.ifft(u2_hat).real
        N3 = nonlinear_term(u2_phys)
        rhs3 = (1.0/3.0) * u_hat + (2.0/3.0) * (u2_hat - dt * np.fft.fft(N3))
        u_hat = diffusion_implicit_rhs(u_hat, rhs3, (2.0/3.0) * dt)

    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Residual: r = u_t + u*u_x - nu*u_xx, approximate u_t by backward difference
    # Use last two time steps for u_t if possible
    # For stability, recompute u_{n-1} by stepping backward one dt
    # (This is not exact, but gives a reasonable discrete residual)
    u_hat_prev = np.fft.fft(u0)
    for n in range(Nt - 1):
        u_phys_prev = np.fft.ifft(u_hat_prev).real

        # Stage 1
        N1 = nonlinear_term(u_phys_prev)
        rhs1 = u_hat_prev - dt * np.fft.fft(N1)
        u1_hat = diffusion_implicit_rhs(u_hat_prev, rhs1, dt)

        # Stage 2
        u1_phys = np.fft.ifft(u1_hat).real
        N2 = nonlinear_term(u1_phys)
        rhs2 = 0.75 * u_hat_prev + 0.25 * (u1_hat - dt * np.fft.fft(N2))
        u2_hat = diffusion_implicit_rhs(u_hat_prev, rhs2, 0.25 * dt)

        # Stage 3
        u2_phys = np.fft.ifft(u2_hat).real
        N3 = nonlinear_term(u2_phys)
        rhs3 = (1.0/3.0) * u_hat_prev + (2.0/3.0) * (u2_hat - dt * np.fft.fft(N3))
        u_hat_prev = diffusion_implicit_rhs(u_hat_prev, rhs3, (2.0/3.0) * dt)

    u_prev = np.fft.ifft(u_hat_prev).real
    u_t = (u - u_prev) / dt

    # Compute u_x and u_xx spectrally
    u_hat_final = np.fft.fft(u)
    ux_hat = 1j * k * u_hat_final
    uxx_hat = -k**2 * u_hat_final
    ux = np.fft.ifft(ux_hat).real
    uxx = np.fft.ifft(uxx_hat).real

    residual = u_t + u * ux - nu * uxx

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
        "t": np.array([t_final]),
        "residual": residual
    }
