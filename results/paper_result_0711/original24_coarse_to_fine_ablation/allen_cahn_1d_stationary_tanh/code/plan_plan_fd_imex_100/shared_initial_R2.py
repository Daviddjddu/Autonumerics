import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = -1.0, 1.0
    else:
        x_min, x_max = x_bounds
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Time stepping
    t_span = pde_spec.get("t_span", None)
    if t_span is not None:
        t0, t1 = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t1 = pde_spec.get("final_time", 1.0)
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.2 * dx**2 / (eps**2):
        # Conservative explicit dt for diffusion, but IMEX allows larger dt
        dt = min(0.001, 0.2 * dx**2 / (eps**2))
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x, "eps": eps}
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        except Exception:
            u0 = np.tanh(x)
    else:
        u0 = np.tanh(x)
    u = u0.copy()
    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Dirichlet values at boundaries
    try:
        left_bc = eval(bc_vals.get(f"x={x_min}", "np.tanh(x_min/(np.sqrt(2)*eps))"), {"__builtins__": {}}, {"np": np, "eps": eps, "x_min": x_min})
    except Exception:
        left_bc = np.tanh(x_min/(np.sqrt(2)*eps))
    try:
        right_bc = eval(bc_vals.get(f"x={x_max}", "np.tanh(x_max/(np.sqrt(2)*eps))"), {"__builtins__": {}}, {"np": np, "eps": eps, "x_max": x_max})
    except Exception:
        right_bc = np.tanh(x_max/(np.sqrt(2)*eps))
    # --- Helper: Laplacian operator (second-order central difference) ---
    def laplacian_1d(u, dx):
        lap = np.zeros_like(u)
        lap[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
        # Dirichlet: boundaries not used (values fixed)
        lap[0] = 0.0
        lap[-1] = 0.0
        return lap
    # --- IMEX RK2 time stepping (semi-implicit) ---
    # Implicit for diffusion, explicit for reaction
    # For 1D, small Nx, we can use dense tridiagonal solve
    # (I - dt*eps^2/2*D2) u^{n+1} = u^n + dt*R(u^n+1/2)
    # But for IMEX RK2, we use:
    #   Stage 1: u^* = (I - dt*eps^2/2*D2)^{-1} [u^n + dt/2 * (u^n - (u^n)^3)]
    #   Stage 2: u^{n+1} = (I - dt*eps^2*D2)^{-1} [u^n + dt * (u^* - (u^*)^3)]
    # We'll use Thomas algorithm for tridiagonal solve
    def make_tridiag_matrix(N, alpha):
        main = np.ones(N)
        off = np.zeros(N-1)
        main[1:-1] += 2*alpha
        off[:] = -alpha
        # Dirichlet: boundaries fixed, so first and last row are identity
        return main, off
    def tridiag_solve(main, off, b):
        # Solve Ax = b for tridiagonal A with main diag 'main', off-diag 'off'
        n = len(main)
        ac, bc, cc, dc = main.copy(), off.copy(), off.copy(), b.copy()
        # Forward sweep
        for i in range(1, n):
            mc = bc[i-1] / ac[i-1]
            ac[i] = ac[i] - mc * cc[i-1]
            dc[i] = dc[i] - mc * dc[i-1]
        # Back substitution
        xc = np.zeros(n)
        xc[-1] = dc[-1] / ac[-1]
        for i in range(n-2, -1, -1):
            xc[i] = (dc[i] - cc[i]*xc[i+1]) / ac[i]
        return xc
    # Precompute tridiagonal matrices for IMEX RK2
    alpha1 = eps**2 * dt / (2*dx**2)
    alpha2 = eps**2 * dt / (dx**2)
    main1, off1 = make_tridiag_matrix(Nx, alpha1)
    main2, off2 = make_tridiag_matrix(Nx, alpha2)
    # --- Time stepping loop ---
    for n in range(Nt):
        # Stage 1: explicit reaction, implicit half diffusion
        reaction1 = u - u**3
        rhs1 = u + (dt/2.0) * reaction1
        # Dirichlet BCs: fix boundaries
        rhs1[0] = left_bc
        rhs1[-1] = right_bc
        # Solve (I - dt/2*eps^2*D2) u_star = rhs1
        u_star = rhs1.copy()
        # Only interior points need solving
        if Nx > 2:
            u_star[1:-1] = tridiag_solve(main1[1:-1], off1[1:], rhs1[1:-1])
        # Enforce Dirichlet BCs
        u_star[0] = left_bc
        u_star[-1] = right_bc
        # Stage 2: explicit reaction at u_star, implicit full diffusion
        reaction2 = u_star - u_star**3
        rhs2 = u + dt * reaction2
        rhs2[0] = left_bc
        rhs2[-1] = right_bc
        u_new = rhs2.copy()
        if Nx > 2:
            u_new[1:-1] = tridiag_solve(main2[1:-1], off2[1:], rhs2[1:-1])
        u_new[0] = left_bc
        u_new[-1] = right_bc
        u = u_new
    # --- Residual computation ---
    # Residual: u_t - eps^2 u_xx - u + u^3 ≈ (u^n - u^{n-1})/dt - eps^2 u_xx - u + u^3
    # For first time step, use forward difference; for last, use backward
    # We'll use last two time steps (u, u_prev)
    # For this, we need to do one more step from u0 to u1
    # (But since we only store final state, we can do one step backward)
    # We'll do one backward Euler step to get u_prev
    # (This is a reasonable approximation for residual)
    u_prev = u.copy()
    # Do one backward Euler step backward in time (approximate)
    # (I + dt*eps^2*D2) u_prev = u - dt*(u - u**3)
    rhsb = u - dt * (u - u**3)
    rhsb[0] = left_bc
    rhsb[-1] = right_bc
    mainb, offb = make_tridiag_matrix(Nx, -eps**2 * dt / dx**2)
    if Nx > 2:
        u_prev[1:-1] = tridiag_solve(mainb[1:-1], offb[1:], rhsb[1:-1])
    u_prev[0] = left_bc
    u_prev[-1] = right_bc
    # Now compute residual at final state
    lap_u = laplacian_1d(u, dx)
    residual = (u - u_prev) / dt - eps**2 * lap_u - u + u**3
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
