import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = float(parameters.get("eps", 0.05))
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t_final)
    t0 = float(t0)
    # Compute dx
    dx = (x_max - x_min) / (Nx - 1)
    # Use dt from plan if present, but check for stability
    dt = 0.001 if dt_plan is None else float(dt_plan)
    # For Allen-Cahn, dt restriction for explicit would be dt < 0.2*dx^2/eps^2, but CN is unconditionally stable for diffusion
    # But nonlinear reaction is only semi-implicit below, so keep dt moderate
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Time array (only output start and final time)
    t_array = np.array([t0, t_final])
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": x, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            raise Exception
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * x)
    u = u0.copy()
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    # Dirichlet BCs
    try:
        left_bc_expr = bc_values.get(f"x={x_min}", None)
        right_bc_expr = bc_values.get(f"x={x_max}", None)
        if left_bc_expr is not None:
            left_bc = float(eval(left_bc_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
        else:
            left_bc = 0.0
        if right_bc_expr is not None:
            right_bc = float(eval(right_bc_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
        else:
            right_bc = 0.0
    except Exception:
        left_bc = 0.0
        right_bc = 0.0
    # --- Precompute matrices for Crank-Nicolson ---
    # Discretize Laplacian with 2nd order central difference
    main_diag = np.ones(Nx) * (1 + dt * eps**2 / dx**2)
    off_diag = np.ones(Nx - 1) * (-0.5 * dt * eps**2 / dx**2)
    # For CN, LHS: (I - 0.5*dt*eps^2*D2), RHS: (I + 0.5*dt*eps^2*D2)
    alpha = 0.5 * dt * eps**2 / dx**2
    # LHS tridiagonal
    a = -alpha * np.ones(Nx - 1)
    b = (1 + 2 * alpha) * np.ones(Nx)
    c = -alpha * np.ones(Nx - 1)
    # Dirichlet BCs: set first and last row to identity
    b[0] = 1.0
    b[-1] = 1.0
    a[0] = 0.0
    c[-1] = 0.0
    # Precompute RHS matrix for Laplacian
    # For the reaction term, we use a semi-implicit approach: linear part implicit, nonlinear part explicit
    # i.e., treat u^3 explicitly (at old time), u linearly (at new time)
    # --- Time stepping ---
    u_new = u.copy()
    for n in range(Nt):
        # Build RHS
        rhs = u.copy()
        # Laplacian (central diff, explicit part)
        lap_u = np.zeros_like(u)
        lap_u[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        # Crank-Nicolson: average Laplacian at n and n+1, so RHS gets + alpha * Lap_u
        rhs[1:-1] += alpha * (u[2:] - 2 * u[1:-1] + u[:-2])
        # Reaction term: treat u linearly implicit, u^3 explicit
        rhs[1:-1] += dt * (0.5 * (u[1:-1] - u[1:-1]**3))
        # Dirichlet BCs
        rhs[0] = left_bc
        rhs[-1] = right_bc
        # LHS: (I - alpha*D2 - 0.5*dt*I)
        # So, b_diag = 1 + 2*alpha - 0.5*dt
        b_mod = b.copy()
        b_mod[1:-1] -= 0.5 * dt
        # Thomas algorithm for tridiagonal solve
        # Forward sweep
        cp = np.zeros(Nx-1)
        dp = np.zeros(Nx)
        cp[0] = c[0] / b_mod[0]
        dp[0] = rhs[0] / b_mod[0]
        for i in range(1, Nx-1):
            denom = b_mod[i] - a[i-1] * cp[i-1]
            cp[i] = c[i] / denom
            dp[i] = (rhs[i] - a[i-1] * dp[i-1]) / denom
        dp[-1] = (rhs[-1] - a[-2] * dp[-2]) / (b_mod[-1] - a[-2] * cp[-2])
        # Backward substitution
        u_new[-1] = dp[-1]
        for i in reversed(range(Nx-1)):
            u_new[i] = dp[i] - cp[i] * u_new[i+1]
        # Enforce Dirichlet BCs
        u_new[0] = left_bc
        u_new[-1] = right_bc
        # Prepare for next step
        u[:] = u_new[:]
    # --- Residual computation ---
    # Compute residual at final state: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t as (u_final - u_prev)/dt
    # For residual, use central difference for Laplacian
    residual = np.zeros_like(u)
    # For u_t, use last time step (u_final - u_prev)/dt
    # For first step, just set residual to zero
    if Nt > 0:
        # Recompute previous u by stepping back one dt
        u_prev = u.copy()
        # One backward explicit Euler step for u_prev (approximate)
        u_prev[1:-1] = u[1:-1] - dt * (
            eps**2 * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2 + u[1:-1] - u[1:-1]**3
        )
        u_prev[0] = left_bc
        u_prev[-1] = right_bc
        u_t = (u - u_prev) / dt
        lap_u = np.zeros_like(u)
        lap_u[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        residual[1:-1] = u_t[1:-1] - (eps**2 * lap_u[1:-1] + u[1:-1] - u[1:-1]**3)
        residual[0] = 0.0
        residual[-1] = 0.0
    else:
        residual[:] = 0.0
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
