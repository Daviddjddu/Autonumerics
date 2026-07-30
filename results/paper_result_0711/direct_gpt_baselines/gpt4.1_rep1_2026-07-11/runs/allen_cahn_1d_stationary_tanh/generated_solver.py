import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    eps = pde_spec["parameters"]["eps"]
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    t0, t1 = pde_spec["t_span"]
    final_time = pde_spec["final_time"]
    Nx = 201  # spatial points (fine grid for sharp interface)
    Nt = 2000  # time steps (small dt for stability)
    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]
    dt = (t1 - t0) / Nt
    t = np.linspace(t0, t1, Nt+1)
    # Initial condition
    u = np.tanh(x / (np.sqrt(2) * eps))
    # Dirichlet BCs
    bc_left = np.tanh(x_min / (np.sqrt(2) * eps))
    bc_right = np.tanh(x_max / (np.sqrt(2) * eps))
    # Precompute for implicit diffusion
    alpha = eps**2 * dt / dx**2
    main_diag = (1 + 2*alpha) * np.ones(Nx-2)
    off_diag = -alpha * np.ones(Nx-3)
    A = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    # Time stepping (Strang splitting: implicit diffusion, explicit reaction)
    u_hist = np.zeros((Nt+1, Nx))
    u_hist[0] = u.copy()
    for n in range(Nt):
        # 1. Half reaction (explicit)
        u[1:-1] += 0.5*dt * (u[1:-1] - u[1:-1]**3)
        # 2. Diffusion (implicit, solve (I - dt*eps^2*D2) u = u_old)
        rhs = u[1:-1].copy()
        # Dirichlet BCs
        rhs[0] += alpha * bc_left
        rhs[-1] += alpha * bc_right
        u_new_inner = np.linalg.solve(A, rhs)
        u[1:-1] = u_new_inner
        u[0] = bc_left
        u[-1] = bc_right
        # 3. Half reaction (explicit)
        u[1:-1] += 0.5*dt * (u[1:-1] - u[1:-1]**3)
        u_hist[n+1] = u.copy()
    # Residual at final time
    u_final = u_hist[-1]
    # Compute u_xx at final time
    u_xx = np.zeros_like(u_final)
    u_xx[1:-1] = (u_final[2:] - 2*u_final[1:-1] + u_final[:-2]) / dx**2
    # Dirichlet BCs: set residual to zero at boundaries
    residual = np.zeros_like(u_final)
    residual[1:-1] = (u_final[1:-1] - u_final[1:-1]**3) + eps**2 * u_xx[1:-1]
    # Time derivative (backward difference)
    u_t = (u_final - u_hist[-2]) / dt
    residual[1:-1] -= u_t[1:-1]
    # Output
    return {
        "u": u_hist[-1],
        "coords": {"x": x, "t": t[-1]},
        "residual": residual
    }
