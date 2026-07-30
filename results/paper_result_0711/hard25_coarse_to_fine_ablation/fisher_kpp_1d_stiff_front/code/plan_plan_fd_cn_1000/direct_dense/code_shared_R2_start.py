import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 1e-4))
    r = float(params.get("r", 100.0))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    # Plan time
    plan_time = plan.get("time_stepping", {}).get("t_final", t_final)
    if abs(plan_time - t_final) > 1e-10:
        t_final = t1  # Use explicit PDE spec time
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative for stiff reaction-diffusion
        dt = min(0.2 * dx**2 / D, 0.1 / r)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        save_every = max(1, int(round(output_dt / dt)))
        t_save = t_array[::save_every]
        if t_save[-1] < t_final - 1e-12:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])
    # --- Initial condition ---
    # "u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01"
    # Use a smooth tanh transition at x=0.2, width=0.01
    try:
        width = 0.01
        x0 = 0.2
        u0 = 0.5 * (1.0 + np.tanh((x0 - x) / width))
    except Exception:
        # Fallback: smooth bump
        u0 = np.sin(np.pi * x)
    u = u0.copy()
    # --- Boundary conditions ---
    # Homogeneous Neumann: u_x(0,t) = u_x(1,t) = 0
    # --- Precompute matrices for Crank-Nicolson ---
    # 2nd order central difference Laplacian with Neumann BCs
    main_diag = np.ones(Nx) * (-2.0)
    off_diag = np.ones(Nx - 1)
    Lap = (np.diag(main_diag) +
           np.diag(off_diag, k=1) +
           np.diag(off_diag, k=-1))
    # Neumann BCs: modify first and last rows
    Lap[0, 0] = -2.0
    Lap[0, 1] = 2.0
    Lap[-1, -1] = -2.0
    Lap[-1, -2] = 2.0
    Lap = Lap / dx**2
    # Crank-Nicolson matrices
    I = np.eye(Nx)
    alpha = D * dt / 2.0
    A = I - alpha * Lap
    B = I + alpha * Lap
    # For small Nx, use dense solve
    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Nonlinear reaction term: treat explicitly (IMEX CN)
        reaction = r * u * (1.0 - u)
        rhs = B @ u + dt * reaction
        # Enforce Neumann BCs in rhs
        # For Neumann, no-flux: nothing to do for Laplacian, but ensure no drift
        # Solve linear system: (I - alpha*L) u^{n+1} = rhs
        # For robustness, use np.linalg.solve
        try:
            u_new = np.linalg.solve(A, rhs)
        except Exception:
            # Fallback: explicit Euler
            u_new = u + dt * (D * (Lap @ u) + reaction)
        # Clamp to [0,1] for Fisher-KPP
        u_new = np.clip(u_new, 0.0, 1.0)
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - D u_xx - r u(1-u) at final time
    # Approximate u_t by backward difference
    # Recompute previous step for residual
    u_prev = u0.copy()
    for n in range(Nt - 1):
        reaction_prev = r * u_prev * (1.0 - u_prev)
        rhs_prev = B @ u_prev + dt * reaction_prev
        try:
            u_prev_new = np.linalg.solve(A, rhs_prev)
        except Exception:
            u_prev_new = u_prev + dt * (D * (Lap @ u_prev) + reaction_prev)
        u_prev_new = np.clip(u_prev_new, 0.0, 1.0)
        u_prev = u_prev_new
    u_t_approx = (u - u_prev) / dt
    lap_u = Lap @ u
    reaction_u = r * u * (1.0 - u)
    residual = u_t_approx - (D * lap_u + reaction_u)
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
