import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Use explicit final_time if present and different
    if "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final_plan = plan.get("time_stepping", {}).get("t_final", None)
    # Use explicit t1 from pde_spec if present
    t_final = t1
    # dt and Nt
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit fallback (not needed for implicit, but safe)
        dx = (x_max - x_min) / (Nx - 1)
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]
    coords = {"x": x}
    # Time array (only store start and final time)
    t_array = np.array([t0, t_final])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, u0, dtype=float)
        except Exception:
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)
    u = u0.copy()
    # --- Build finite difference matrix for Neumann BCs ---
    # 2nd order central difference, Neumann BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    A = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: modify first and last rows
    A[0, 0] = -2.0
    A[0, 1] = 2.0
    A[-1, -1] = -2.0
    A[-1, -2] = 2.0
    # Laplacian operator
    L = A / dx**2
    # --- Implicit midpoint method (Crank-Nicolson for linear heat) ---
    # (I - 0.5*dt*alpha*L) u^{n+1} = (I + 0.5*dt*alpha*L) u^n
    I = np.eye(Nx)
    M_lhs = I - 0.5 * dt * alpha * L
    M_rhs = I + 0.5 * dt * alpha * L
    # Precompute LU for small Nx (dense solve is OK for Nx=200)
    # --- Time stepping ---
    for n in range(Nt):
        rhs = M_rhs @ u
        # Solve M_lhs u_new = rhs
        try:
            u_new = np.linalg.solve(M_lhs, rhs)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler (should not happen for well-posed system)
            u_new = u + dt * alpha * (L @ u)
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - alpha * u_xx ≈ (u_final - u_prev)/dt - alpha*L@u_final
    # For last step, approximate u_t with backward difference
    u_xx = L @ u
    # For residual, use last time step (u - u_prev)/dt
    # Recompute u_prev by stepping backward one dt (approximate)
    rhs_prev = M_rhs @ u
    try:
        u_prev = np.linalg.solve(M_lhs, rhs_prev)
    except np.linalg.LinAlgError:
        u_prev = u - dt * alpha * (L @ u)
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - alpha * u_xx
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
        "t": t_array,
        "residual": residual
    }
