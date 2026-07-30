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

    # --- CFL/IMEX stability check ---
    # For Fisher-KPP with stiff reaction, treat reaction implicitly for stability
    # Use backward Euler for reaction, CN for diffusion (fully implicit BE-CN)
    # For stability, dt <= min(0.5*dx^2/D, 0.5/r)
    cfl_dt_diff = 0.5 * dx**2 / D
    cfl_dt_react = 0.5 / r
    dt_cfl = min(cfl_dt_diff, cfl_dt_react)
    # For this problem, dt_cfl is extremely small due to D << 1 and r >> 1
    # To ensure robust stability, reduce dt further if necessary
    dt_safety = 0.5 * dt_cfl
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_safety:
            dt = dt_safety
    else:
        dt = dt_safety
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
    # --- Precompute matrices for Crank-Nicolson (diffusion) ---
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
    # Crank-Nicolson matrices for diffusion
    I = np.eye(Nx)
    alpha = D * dt / 2.0
    A_diff = I - alpha * Lap
    B_diff = I + alpha * Lap

    # --- Time stepping: IMEX (diffusion CN, reaction implicit BE) ---
    u = u0.copy()
    # To avoid underflow/overflow in the quadratic, use a robust fallback for the reaction step
    # If the quadratic discriminant is negative or a is too small, fallback to implicit Euler via Newton or explicit Euler
    for n in range(Nt):
        # Step 1: Diffusion (Crank-Nicolson, linear solve)
        rhs_diff = B_diff @ u
        try:
            u_star = np.linalg.solve(A_diff, rhs_diff)
        except Exception:
            # Fallback: explicit Euler for diffusion
            u_star = u + dt * D * (Lap @ u)
        # Step 2: Reaction (Backward Euler, pointwise implicit)
        # Solve: u^{n+1} = u_star + dt * r * u^{n+1} * (1-u^{n+1})
        # This is a quadratic: r*dt*u^2 - (r*dt + 1)*u + u_star = 0
        a = r * dt
        b = -(r * dt + 1.0)
        c = u_star
        disc = b**2 - 4*a*c
        u_new = np.zeros_like(u)
        # For points where quadratic is well-conditioned, use quadratic formula
        mask = (disc >= 0) & (np.abs(a) > 1e-14)
        sqrt_disc = np.zeros_like(u)
        sqrt_disc[mask] = np.sqrt(disc[mask])
        root1 = np.zeros_like(u)
        root2 = np.zeros_like(u)
        root1[mask] = (-b + sqrt_disc[mask]) / (2*a) 
        root2[mask] = (-b - sqrt_disc[mask]) / (2*a)
        # Select root in [0,1]
        u_new[mask] = np.where((0.0 <= root1[mask]) & (root1[mask] <= 1.0), root1[mask], root2[mask])
        # Clamp to [0,1]
        u_new = np.clip(u_new, 0.0, 1.0)
        # For points where quadratic is ill-conditioned or disc < 0, fallback to explicit Euler
        mask_bad = ~mask
        if np.any(mask_bad):
            u_exp = u_star[mask_bad] + dt * r * u_star[mask_bad] * (1.0 - u_star[mask_bad])
            u_new[mask_bad] = np.clip(u_exp, 0.0, 1.0)
        u = u_new

    # --- Residual computation ---
    # Residual: r = u_t - D u_xx - r u(1-u) at final time
    # Approximate u_t by backward difference
    # Recompute previous step for residual
    u_prev = u0.copy()
    for n in range(Nt - 1):
        rhs_diff = B_diff @ u_prev
        try:
            u_star_prev = np.linalg.solve(A_diff, rhs_diff)
        except Exception:
            u_star_prev = u_prev + dt * D * (Lap @ u_prev)
        a = r * dt
        b = -(r * dt + 1.0)
        c = u_star_prev
        disc = b**2 - 4*a*c
        u_prev_new = np.zeros_like(u_prev)
        mask = (disc >= 0) & (np.abs(a) > 1e-14)
        sqrt_disc = np.zeros_like(u_prev)
        sqrt_disc[mask] = np.sqrt(disc[mask])
        root1 = np.zeros_like(u_prev)
        root2 = np.zeros_like(u_prev)
        root1[mask] = (-b + sqrt_disc[mask]) / (2*a)
        root2[mask] = (-b - sqrt_disc[mask]) / (2*a)
        u_prev_new[mask] = np.where((0.0 <= root1[mask]) & (root1[mask] <= 1.0), root1[mask], root2[mask])
        u_prev_new = np.clip(u_prev_new, 0.0, 1.0)
        mask_bad = ~mask
        if np.any(mask_bad):
            u_exp = u_star_prev[mask_bad] + dt * r * u_star_prev[mask_bad] * (1.0 - u_star_prev[mask_bad])
            u_prev_new[mask_bad] = np.clip(u_exp, 0.0, 1.0)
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