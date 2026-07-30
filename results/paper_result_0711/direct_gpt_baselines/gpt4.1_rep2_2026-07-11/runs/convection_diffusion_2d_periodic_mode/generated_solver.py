import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    c_x = pde_spec["parameters"]["c_x"]
    c_y = pde_spec["parameters"]["c_y"]
    nu = pde_spec["parameters"]["nu"]
    x_min, x_max = pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]
    y_min, y_max = pde_spec["domain"]["y_min"], pde_spec["domain"]["y_max"]
    t0, t1 = pde_spec["t_span"]
    final_time = pde_spec["final_time"]
    initial_condition = pde_spec["initial_condition"]

    # Discretization parameters
    Nx = 64
    Ny = 64
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min, x_max - dx, Nx)
    y = np.linspace(y_min, y_max - dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time step (CFL for convection and diffusion)
    max_c = np.sqrt(c_x**2 + c_y**2)
    dt_adv = min(dx, dy) / (abs(c_x) + abs(c_y) + 1e-12)
    dt_diff = 0.25 * min(dx, dy)**2 / (nu + 1e-12)
    dt = min(dt_adv, dt_diff, 0.002)
    Nt = int(np.ceil((final_time - t0) / dt))
    dt = (final_time - t0) / Nt  # adjust to hit final_time exactly
    t = np.linspace(t0, final_time, Nt+1)

    # Initial condition
    u = eval(initial_condition, {"np": np, "x": X, "y": Y})

    # Helper functions for periodic finite differences
    def periodic_roll(a, shift, axis):
        return np.roll(a, shift, axis=axis)

    def u_x(u):
        return (periodic_roll(u, -1, axis=0) - periodic_roll(u, 1, axis=0)) / (2*dx)

    def u_y(u):
        return (periodic_roll(u, -1, axis=1) - periodic_roll(u, 1, axis=1)) / (2*dy)

    def u_xx(u):
        return (periodic_roll(u, -1, axis=0) - 2*u + periodic_roll(u, 1, axis=0)) / dx**2

    def u_yy(u):
        return (periodic_roll(u, -1, axis=1) - 2*u + periodic_roll(u, 1, axis=1)) / dy**2

    # Time stepping: Strang splitting (diffusion: implicit, convection: explicit upwind)
    def step(u):
        # 1. Half diffusion step (implicit in x and y, ADI)
        u = diffusion_adi(u, dt/2)
        # 2. Full convection step (explicit upwind)
        u = convection_upwind(u, dt)
        # 3. Half diffusion step
        u = diffusion_adi(u, dt/2)
        return u

    # Implicit diffusion using ADI (Peaceman-Rachford)
    def diffusion_adi(u, dt_):
        # Step 1: implicit in x, explicit in y
        alpha_x = nu * dt_ / (2*dx**2)
        alpha_y = nu * dt_ / (2*dy**2)
        u_star = np.empty_like(u)
        # Solve (I - alpha_x Lx) u* = (I + alpha_y Ly) u
        for j in range(Ny):
            rhs = u[:,j] + alpha_y * (periodic_roll(u, -1, axis=1)[:,j] - 2*u[:,j] + periodic_roll(u, 1, axis=1)[:,j])
            u_star[:,j] = solve_periodic_tridiag(1+2*alpha_x, -alpha_x, -alpha_x, rhs)
        # Step 2: implicit in y, explicit in x
        u_new = np.empty_like(u)
        for i in range(Nx):
            rhs = u_star[i,:] + alpha_x * (periodic_roll(u_star, -1, axis=0)[i,:] - 2*u_star[i,:] + periodic_roll(u_star, 1, axis=0)[i,:])
            u_new[i,:] = solve_periodic_tridiag(1+2*alpha_y, -alpha_y, -alpha_y, rhs)
        return u_new

    # Periodic tridiagonal solver (cyclic Thomas algorithm)
    def solve_periodic_tridiag(a, b, c, d):
        N = d.size
        # Main tridiagonal
        ab = np.zeros((3, N))
        ab[0,1:] = c
        ab[1,:] = a
        ab[2,:-1] = b
        # Sherman-Morrison for periodicity
        # Solve Ax = d, where A is cyclic tridiagonal
        # First, solve A0 x0 = d, A0 v = r
        # r = [1, 0, ..., 0, 1]
        # A0 is tridiagonal part, A = A0 + uv^T
        from numpy.linalg import solve
        # Build tridiagonal A0
        A0 = np.zeros((N,N))
        for i in range(N):
            A0[i,i] = a
            A0[i,(i-1)%N] = b
            A0[i,(i+1)%N] = c
        A0[0,-1] = 0
        A0[-1,0] = 0
        # Solve A0 x0 = d
        x0 = solve(A0, d)
        # Solve A0 v = r
        r = np.zeros(N)
        r[0] = 1
        r[-1] = 1
        v = solve(A0, r)
        # Correction
        fact = (x0[0] + x0[-1]) / (1 + v[0] + v[-1])
        x = x0 - fact * v
        return x

    # Explicit upwind for convection (periodic)
    def convection_upwind(u, dt_):
        # Upwind in x
        if c_x >= 0:
            u_x_up = (u - periodic_roll(u, 1, axis=0)) / dx
        else:
            u_x_up = (periodic_roll(u, -1, axis=0) - u) / dx
        # Upwind in y
        if c_y >= 0:
            u_y_up = (u - periodic_roll(u, 1, axis=1)) / dy
        else:
            u_y_up = (periodic_roll(u, -1, axis=1) - u) / dy
        return u - dt_ * (c_x * u_x_up + c_y * u_y_up)

    # Time integration
    for n in range(Nt):
        u = step(u)

    # Compute residual at final time
    u_xv = u_x(u)
    u_yv = u_y(u)
    u_xxv = u_xx(u)
    u_yyv = u_yy(u)
    # Approximate u_t by backward difference
    if Nt > 0:
        u_prev = eval(initial_condition, {"np": np, "x": X, "y": Y})
        u_tmp = u_prev.copy()
        for n in range(Nt-1):
            u_tmp = step(u_tmp)
        u_t_num = (u - u_tmp) / dt
    else:
        u_t_num = np.zeros_like(u)
    residual = u_t_num + c_x * u_xv + c_y * u_yv - nu * (u_xxv + u_yyv)

    coords = {'x': x, 'y': y, 't': t[-1]}
    return {'u': u, 'coords': coords, 'residual': residual}
