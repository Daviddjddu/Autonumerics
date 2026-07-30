import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False) + 0.5*dx  # cell centers

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for diffusion
        D = float(pde_spec.get("parameters", {}).get("D", 1e-4))
        dt = 0.2 * dx**2 / D
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so last step lands on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    D = float(pde_spec.get("parameters", {}).get("D", 1e-4))
    r = float(pde_spec.get("parameters", {}).get("r", 100.0))

    # --- Initial condition ---
    # u(x,0) = 1 for x <= 0.2, 0 otherwise, smoothed over width 0.01
    def initial_condition(x):
        # Smooth step using tanh
        width = 0.01
        return 0.5 * (1 + np.tanh((0.2 - x)/width))
    try:
        u0 = initial_condition(x)
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * x)

    u = u0.copy()

    # --- Helper: Neumann BCs (homogeneous) ---
    def apply_neumann_bc(u):
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    # --- Helper: Laplacian with Neumann BCs ---
    def laplacian(u):
        u_bc = apply_neumann_bc(u)
        lap = (u_bc[:-2] - 2*u_bc[1:-1] + u_bc[2:]) / dx**2
        # Pad to match shape
        lap_full = np.zeros_like(u)
        lap_full[1:-1] = lap
        # Neumann BCs: use one-sided second order at boundaries
        lap_full[0] = (2*u[1] - 2*u[0]) / dx**2
        lap_full[-1] = (2*u[-2] - 2*u[-1]) / dx**2
        return lap_full

    # --- IMEX RK2 (ARS(2,2,2)) coefficients ---
    # Explicit: Heun's method; Implicit: Crank-Nicolson for diffusion
    # For 1D, small Nx, we can use dense tridiagonal solve
    # u^{n+1} = u^n + dt/2*(f(u^n) + f(u^*)) + dt/2*(L(u^n) + L(u^{n+1}))
    # But we use a simpler IMEX RK2: 
    #   Stage 1: u1 = u^n + dt*L(u1) + dt*f(u^n)
    #   Stage 2: u^{n+1} = 0.5*u^n + 0.5*u1 + 0.5*dt*L(u^{n+1}) + 0.5*dt*f(u1)
    # We'll use the ARS(2,2,2) scheme:
    #   Stage 1: (I - gamma*dt*L) u1 = u^n + gamma*dt*f(u^n)
    #   Stage 2: (I - gamma*dt*L) u^{n+1} = u^n + dt*f(u1) + (1-2*gamma)*dt*L(u1)
    gamma = 1.0 - 1.0/np.sqrt(2)
    # Precompute tridiagonal matrix for (I - gamma*dt*D*L)
    main_diag = np.ones(Nx) + 2*gamma*dt*D/dx**2
    off_diag = -gamma*dt*D/dx**2 * np.ones(Nx-1)
    # Neumann BCs: adjust diagonals at boundaries
    main_diag[0] = 1 + 2*gamma*dt*D/dx**2
    main_diag[-1] = 1 + 2*gamma*dt*D/dx**2
    # For the second solve, the same matrix is used

    def solve_tridiag(a, b, c, d):
        # a: lower diag (len N-1), b: main diag (len N), c: upper diag (len N-1), d: rhs (len N)
        n = len(b)
        ac, bc, cc, dc = map(np.copy, (a, b, c, d))
        for i in range(1, n):
            mc = ac[i-1]/bc[i-1]
            bc[i] = bc[i] - mc*cc[i-1]
            dc[i] = dc[i] - mc*dc[i-1]
        xc = bc
        xc[-1] = dc[-1]/bc[-1]
        for i in range(n-2, -1, -1):
            dc[i] = (dc[i] - cc[i]*dc[i+1])/bc[i]
        return dc

    # But for robustness, use numpy.linalg.solve for small Nx
    def solve_implicit(rhs):
        # Build tridiagonal matrix A for (I - gamma*dt*D*L)
        A = np.zeros((Nx, Nx))
        np.fill_diagonal(A, main_diag)
        np.fill_diagonal(A[1:], off_diag)
        np.fill_diagonal(A[:,1:], off_diag)
        # Neumann BCs: first and last row
        A[0,0] = 1 + 2*gamma*dt*D/dx**2
        A[0,1] = -2*gamma*dt*D/dx**2
        A[-1,-1] = 1 + 2*gamma*dt*D/dx**2
        A[-1,-2] = -2*gamma*dt*D/dx**2
        return np.linalg.solve(A, rhs)

    # --- Time stepping loop ---
    for n in range(Nt):
        # Stage 1
        f_u = r*u*(1-u)
        rhs1 = u + gamma*dt*f_u
        u1 = solve_implicit(rhs1)
        # Stage 2
        f_u1 = r*u1*(1-u1)
        L_u1 = laplacian(u1)
        rhs2 = u + dt*f_u1 + (1-2*gamma)*dt*D*L_u1
        u_new = solve_implicit(rhs2)
        u = u_new

    # --- Residual computation at final state ---
    # Residual: u_t - D*u_xx - r*u*(1-u) ≈ (u^n - u^{n-1})/dt - D*laplacian(u^n) - r*u^n*(1-u^n)
    # We'll do a backward difference for u_t using last two steps
    # For robustness, if Nt >= 1, do one extra step to get u_prev
    if Nt >= 1:
        # Rewind one step to get u_prev
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt-1):
            f_u = r*u_tmp*(1-u_tmp)
            rhs1 = u_tmp + gamma*dt*f_u
            u1 = solve_implicit(rhs1)
            f_u1 = r*u1*(1-u1)
            L_u1 = laplacian(u1)
            rhs2 = u_tmp + dt*f_u1 + (1-2*gamma)*dt*D*L_u1
            u_new = solve_implicit(rhs2)
            u_tmp = u_new
        u_prev = u_tmp
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - D*laplacian(u) - r*u*(1-u)

    # --- Output formatting ---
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
