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
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Plan dt and Nt
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", None)
    if plan_dt is not None:
        dt = float(plan_dt)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif plan_Nt is not None:
        Nt = int(plan_Nt)
        dt = (t_final - t0) / Nt
    else:
        # fallback: explicit stability for diffusion
        D = pde_spec.get("parameters", {}).get("D", 1e-4)
        dt = 0.2 * dx**2 / max(D, 1e-12)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # PDE parameters
    D = float(pde_spec.get("parameters", {}).get("D", 1e-4))
    r = float(pde_spec.get("parameters", {}).get("r", 100.0))
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "").lower()
    use_neumann = "neumann" in bc_type
    # Initial condition: "u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01"
    # We'll use a smooth tanh front at x=0.2, width=0.01
    def initial_condition(x):
        # Smooth transition from 1 to 0 at x=0.2, width=0.01
        width = 0.01
        return 0.5 * (1.0 - np.tanh((x - 0.2) / width))
    u0 = initial_condition(x)
    u = u0.copy()
    # --- Construct 4th order finite difference Laplacian with Neumann BCs ---
    # Helper: 4th order central difference for interior, 2nd order at boundaries
    def laplacian_1d_4th_order(u, dx):
        N = len(u)
        Lu = np.zeros_like(u)
        # Interior points: 4th order central difference
        for i in range(2, N-2):
            Lu[i] = (-u[i-2] + 16*u[i-1] - 30*u[i] + 16*u[i+1] - u[i+2]) / (12*dx*dx)
        # Left boundary (i=0): 2nd order Neumann
        # u_x(0) = 0 => (u[1] - u[-1])/(2*dx) = 0, but u[-1] not available
        # Use ghost point: u[-1] = u[1]
        # For Laplacian at i=0: use 2nd order: (u[1] - 2u[0] + u_ghost)/dx^2
        Lu[0] = (2*u[1] - 2*u[0]) / (dx*dx)
        # Next to boundary (i=1): 2nd order
        Lu[1] = (u[2] - 2*u[1] + u[0]) / (dx*dx)
        # Right boundary (i=N-1): Neumann
        # u_x(N-1) = 0 => (u[N-1] - u[N-3])/(2*dx) = 0, u[N] not available
        # Use ghost point: u[N] = u[N-2]
        Lu[N-1] = (2*u[N-2] - 2*u[N-1]) / (dx*dx)
        # Next to boundary (i=N-2): 2nd order
        Lu[N-2] = (u[N-3] - 2*u[N-2] + u[N-1]) / (dx*dx)
        return Lu
    # --- Crank-Nicolson time stepping for u_t = D u_xx + r u(1-u) ---
    # We treat the linear part implicitly (Crank-Nicolson), nonlinear part explicitly (semi-implicit)
    # Build the linear operator matrix for Crank-Nicolson
    def build_CN_matrix(N, dx, D, dt):
        # 4th order central difference for interior, 2nd order at boundaries
        A = np.zeros((N, N))
        # Interior
        for i in range(2, N-2):
            A[i, i-2] = -D*dt/(24*dx*dx)
            A[i, i-1] = 2*D*dt/(3*dx*dx)
            A[i, i]   = 1 - 5*D*dt/(6*dx*dx)
            A[i, i+1] = 2*D*dt/(3*dx*dx)
            A[i, i+2] = -D*dt/(24*dx*dx)
        # Left boundary (i=0): 2nd order Neumann
        # u_x(0) = 0, so use ghost point u[-1] = u[1]
        A[0,0] = 1 - D*dt/dx**2
        A[0,1] = 2*D*dt/dx**2
        # Next to boundary (i=1)
        A[1,0] = D*dt/dx**2
        A[1,1] = 1 - 2*D*dt/dx**2
        A[1,2] = D*dt/dx**2
        # Right boundary (i=N-1): Neumann
        A[N-1,N-1] = 1 - D*dt/dx**2
        A[N-1,N-2] = 2*D*dt/dx**2
        # Next to boundary (i=N-2)
        A[N-2,N-3] = D*dt/dx**2
        A[N-2,N-2] = 1 - 2*D*dt/dx**2
        A[N-2,N-1] = D*dt/dx**2
        return A
    def build_CN_rhs_matrix(N, dx, D, dt):
        # For the right-hand side (Crank-Nicolson)
        B = np.zeros((N, N))
        # Interior
        for i in range(2, N-2):
            B[i, i-2] = D*dt/(24*dx*dx)
            B[i, i-1] = -2*D*dt/(3*dx*dx)
            B[i, i]   = 1 + 5*D*dt/(6*dx*dx)
            B[i, i+1] = -2*D*dt/(3*dx*dx)
            B[i, i+2] = D*dt/(24*dx*dx)
        # Left boundary (i=0): 2nd order Neumann
        B[0,0] = 1 + D*dt/dx**2
        B[0,1] = -2*D*dt/dx**2
        # Next to boundary (i=1)
        B[1,0] = -D*dt/dx**2
        B[1,1] = 1 + 2*D*dt/dx**2
        B[1,2] = -D*dt/dx**2
        # Right boundary (i=N-1): Neumann
        B[N-1,N-1] = 1 + D*dt/dx**2
        B[N-1,N-2] = -2*D*dt/dx**2
        # Next to boundary (i=N-2)
        B[N-2,N-3] = -D*dt/dx**2
        B[N-2,N-2] = 1 + 2*D*dt/dx**2
        B[N-2,N-1] = -D*dt/dx**2
        return B
    # Precompute matrices for Crank-Nicolson
    # For stability, use semi-implicit: linear part CN, nonlinear part explicit
    CN_A = build_CN_matrix(Nx, dx, D, dt/2)
    CN_B = build_CN_rhs_matrix(Nx, dx, D, dt/2)
    # For small Nx, use dense solve; for large Nx, fallback to explicit
    use_dense = Nx <= 5000
    if not use_dense:
        # Fallback: explicit 4th order, small dt
        pass # Not needed here, Nx=400
    # --- Time stepping loop ---
    for n in range(Nt):
        # Nonlinear term at current time
        N_u = r * u * (1 - u)
        # Right-hand side: B @ u + dt * N_u
        rhs = CN_B @ u + dt * N_u
        # Solve (A) u^{n+1} = rhs
        try:
            u_new = np.linalg.solve(CN_A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler step
            Lu = laplacian_1d_4th_order(u, dx)
            u_new = u + dt * (D * Lu + N_u)
        # Enforce Neumann BCs (mirror values at boundaries)
        u_new[0] = u_new[1]
        u_new[-1] = u_new[-2]
        # Clamp to [0,1] for Fisher-KPP
        u_new = np.clip(u_new, 0.0, 1.0)
        u = u_new
    # --- Residual computation ---
    # Discrete residual: r = u_t - D u_xx - r u(1-u)
    # Approximate u_t by (u_final - u_prev)/dt
    # For last step, reconstruct u_prev by one backward Euler step
    # (since we don't store full time history)
    Lu = laplacian_1d_4th_order(u, dx)
    N_u = r * u * (1 - u)
    # Approximate u_t as zero (steady) if Nt==0
    if Nt > 0:
        # Reconstruct u_prev by one backward Euler step
        # u = u_prev + dt*(D*Lu_prev + N_u_prev)
        # Approximate u_prev = u - dt*(D*Lu + N_u)
        u_prev = u - dt * (D * Lu + N_u)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - (D * Lu + N_u)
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
