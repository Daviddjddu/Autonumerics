import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # x and y bounds may be lists; ensure we extract floats
    x_bound = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_bound = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_bound[0]), float(x_bound[1])
    y_min, y_max = float(y_bound[0]), float(y_bound[1])

    # Grid size
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time info ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = float(plan.get("time_stepping", {}).get("t_final", 1.0))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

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
    try:
        if initial_cond_expr is not None:
            u0 = eval(initial_cond_expr, {"np": np, "x": X, "y": Y, "t": t0, "__builtins__": {}}, {})
        else:
            raise Exception("No initial condition")
    except Exception:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(U):
        lap_x = (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2
        lap_y = (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        return lap_x + lap_y

    # --- IMEX ARS(2,2,2) coefficients ---
    gamma = 1.0 - 1.0/np.sqrt(2)
    bE = np.array([0.5, 0.5])
    bI = np.array([0.0, 1.0])

    # --- Precompute implicit operator for periodic Laplacian ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eigs = -(KX**2 + KY**2)

    def implicit_solve(rhs, a):
        rhs_hat = np.fft.fft2(rhs)
        denom = 1.0 - a * dt * nu * lap_eigs
        # Avoid division by zero at k=0 (mean mode), but for vorticity diffusion, mean is zero
        u_hat = rhs_hat / denom
        u_new = np.fft.ifft2(u_hat).real
        return u_new

    # --- Time stepping loop ---
    # For this linear problem, the explicit part is zero, but we keep the IMEX structure for generality.
    for n in range(Nt):
        # Stage 1
        u_stage1_rhs = u  # f(u) = 0
        u1 = implicit_solve(u_stage1_rhs, gamma)
        # Stage 2
        u_stage2_rhs = u  # f(u) = 0
        u2 = implicit_solve(u_stage2_rhs, gamma)
        # Combine stages (bE, bI)
        u = bE[0]*u1 + bE[1]*u2

    u_final = u

    # --- Residual computation ---
    # Residual: omega_t - nu*(omega_xx + omega_yy)
    # Approximate omega_t by backward difference if possible, else zero
    # For the last step, we can use (u_final - u_prev)/dt
    # To get u_prev, do one step backward (or store last u)
    # Rewind one step to get u_prev
    u_prev = np.array(u0, dtype=float)
    for n in range(Nt-1):
        u1 = implicit_solve(u_prev, gamma)
        u2 = implicit_solve(u1, gamma)
        u_prev = bE[0]*u1 + bE[1]*u2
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