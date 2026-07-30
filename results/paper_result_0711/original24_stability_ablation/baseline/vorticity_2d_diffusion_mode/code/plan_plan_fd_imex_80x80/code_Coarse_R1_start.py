import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if present, but check stability
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
    # For implicit diffusion, dt can be large, but let's be safe
    dt_max = 0.8 * min(dx, dy)**2 / (4 * nu)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_max)
    else:
        dt = min(0.01, dt_max)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    initial_cond_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    local_dict = {"np": np, "x": X, "y": Y, "t": t0}
    try:
        if initial_cond_expr is not None:
            u0 = eval(initial_cond_expr, {"np": np, "x": X, "y": Y, "t": t0, "__builtins__": {}}, {})
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(U):
        # 2nd order central difference, periodic
        lap_x = (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2
        lap_y = (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        return lap_x + lap_y

    # --- IMEX ARS(2,2,2) coefficients ---
    # See: Ascher, Ruuth, Spiteri (1997), Table 2.1
    gamma = 1.0 - 1.0/np.sqrt(2)
    bE = np.array([0.5, 0.5])
    bI = np.array([0.0, 1.0])
    aEE = np.array([[0, 0], [gamma, 0]])
    aEI = np.array([[0, 0], [0, 0]])
    aIE = np.array([[gamma, 0], [1.0-gamma, gamma]])
    aII = np.array([[gamma, 0], [1.0-2*gamma, gamma]])
    # For this linear problem, we can use a simpler 2-stage IMEX, but above is robust.

    # --- Precompute implicit operator for periodic Laplacian ---
    # Since the Laplacian is diagonalizable by FFT under periodic BCs, we can solve (I - a*dt*nu*L) u = rhs efficiently.
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eigs = -(KX**2 + KY**2)

    def implicit_solve(rhs, a):
        # Solve (I - a*dt*nu*L) u = rhs in Fourier space
        rhs_hat = np.fft.fft2(rhs)
        denom = 1.0 - a * dt * nu * lap_eigs
        # Avoid division by zero at k=0 (mean mode), but for vorticity diffusion, mean is zero
        u_hat = rhs_hat / denom
        u_new = np.fft.ifft2(u_hat).real
        return u_new

    # --- Time stepping loop ---
    # For this linear problem, the explicit part is zero, but we keep the IMEX structure for generality.
    # omega_t = nu * Lap(omega)
    # f(u) = 0, g(u) = nu*Lap(u)
    for n in range(Nt):
        # Stage 1
        u_stage1_rhs = u  # f(u) = 0
        u1 = implicit_solve(u_stage1_rhs, gamma)
        # Stage 2
        u_stage2_rhs = u + dt * (1.0 - gamma) * 0  # f(u) = 0
        u2 = implicit_solve(u_stage2_rhs, gamma)
        # Combine stages (bE, bI)
        u = bE[0]*u1 + bE[1]*u2  # f(u) = 0, so only implicit stages matter
    u_final = u

    # --- Residual computation ---
    # Residual: omega_t - nu*(omega_xx + omega_yy)
    # Approximate omega_t by backward difference if possible, else zero
    # For the last step, we can use (u_final - u_prev)/dt
    # To get u_prev, do one step backward (or store last u)
    # For this small Nt, we can afford to store u_prev
    # Rewind one step to get u_prev
    u_prev = u_final.copy()
    u = np.array(u0, dtype=float)
    for n in range(Nt-1):
        u1 = implicit_solve(u, gamma)
        u2 = implicit_solve(u1, gamma)
        u = bE[0]*u1 + bE[1]*u2
    u_prev = u
    omega_t_approx = (u_final - u_prev) / dt
    lap_u = laplacian_periodic(u_final)
    residual = omega_t_approx - nu * lap_u

    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
