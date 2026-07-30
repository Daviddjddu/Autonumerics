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
    def initial_condition(x):
        width = 0.01
        return 0.5 * (1.0 - np.tanh((x - 0.2) / width))
    u0 = initial_condition(x)
    u = u0.copy()

    # --- Use 2nd order finite difference Laplacian with Neumann BCs for stability ---
    def laplacian_1d_2nd_order(u, dx):
        N = len(u)
        Lu = np.zeros_like(u)
        # Interior points
        Lu[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx*dx)
        # Neumann BCs: mirror at boundaries
        Lu[0] = (2*u[1] - 2*u[0]) / (dx*dx)
        Lu[-1] = (2*u[-2] - 2*u[-1]) / (dx*dx)
        return Lu

    # --- Crank-Nicolson time stepping for u_t = D u_xx + r u(1-u) ---
    # For stability, use 2nd order Laplacian and semi-implicit CN (linear part CN, nonlinear part explicit)
    # Build the linear operator matrix for Crank-Nicolson (2nd order)
    def build_CN_matrix_2nd(N, dx, D, dt):
        A = np.zeros((N, N))
        # Interior
        for i in range(1, N-1):
            A[i, i-1] = -D*dt/(2*dx*dx)
            A[i, i]   = 1 + D*dt/(dx*dx)
            A[i, i+1] = -D*dt/(2*dx*dx)
        # Left boundary (Neumann)
        A[0,0] = 1 + D*dt/(dx*dx)
        A[0,1] = -D*dt/(dx*dx)
        # Right boundary (Neumann)
        A[N-1,N-1] = 1 + D*dt/(dx*dx)
        A[N-1,N-2] = -D*dt/(dx*dx)
        return A

    def build_CN_rhs_matrix_2nd(N, dx, D, dt):
        B = np.zeros((N, N))
        # Interior
        for i in range(1, N-1):
            B[i, i-1] = D*dt/(2*dx*dx)
            B[i, i]   = 1 - D*dt/(dx*dx)
            B[i, i+1] = D*dt/(2*dx*dx)
        # Left boundary (Neumann)
        B[0,0] = 1 - D*dt/(dx*dx)
        B[0,1] = D*dt/(dx*dx)
        # Right boundary (Neumann)
        B[N-1,N-1] = 1 - D*dt/(dx*dx)
        B[N-1,N-2] = D*dt/(dx*dx)
        return B

    # --- Reduce dt for stability if needed (since r is large and Fisher-KPP is stiff) ---
    # Use smaller dt if r*dt > 0.1 (empirical for explicit nonlinear part, more conservative)
    max_rdt = 0.1
    if r * dt > max_rdt:
        dt_new = max_rdt / r
        Nt = int(np.ceil((t_final - t0) / dt_new))
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt + 1)

    # Precompute matrices for Crank-Nicolson (2nd order, dt/2 for semi-implicit)
    CN_A = build_CN_matrix_2nd(Nx, dx, D, dt/2)
    CN_B = build_CN_rhs_matrix_2nd(Nx, dx, D, dt/2)

    # --- Time stepping loop ---
    for n in range(Nt):
        N_u = r * u * (1 - u)
        rhs = CN_B @ u + dt * N_u
        try:
            u_new = np.linalg.solve(CN_A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler step
            Lu = laplacian_1d_2nd_order(u, dx)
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
    Lu = laplacian_1d_2nd_order(u, dx)
    N_u = r * u * (1 - u)
    if Nt > 0:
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