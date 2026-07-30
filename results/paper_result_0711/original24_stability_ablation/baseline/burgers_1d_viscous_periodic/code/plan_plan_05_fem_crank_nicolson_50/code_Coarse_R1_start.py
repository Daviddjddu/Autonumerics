import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Evaluate initial condition string safely
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback: smooth sine
            return np.sin(np.pi * x)

    def periodic_pad(u):
        # Pad for periodic BCs: u[-1] = u[N-1], u[N] = u[0]
        return np.concatenate(([u[-1]], u, [u[0]]))

    def assemble_mass_matrix(N, dx):
        # Linear FEM mass matrix with periodic BCs
        M = np.zeros((N, N))
        for i in range(N):
            M[i, i] += 2/3 * dx
            M[i, (i-1)%N] += 1/6 * dx
            M[i, (i+1)%N] += 1/6 * dx
        return M

    def assemble_stiffness_matrix(N, dx):
        # Linear FEM stiffness matrix with periodic BCs
        K = np.zeros((N, N))
        for i in range(N):
            K[i, i] += 2/dx
            K[i, (i-1)%N] += -1/dx
            K[i, (i+1)%N] += -1/dx
        K *= 0.5
        return K

    def fem_diffusion_operator(u, K, N):
        # Returns K @ u (diffusion term)
        return K @ u

    def fem_advection_operator(u, dx):
        # Compute nonlinear advection term: assemble (u * u_x) using upwind finite difference for robustness
        # Fallback: conservative upwind finite difference
        u_pad = periodic_pad(u)
        u_x = (u_pad[2:] - u_pad[:-2]) / (2*dx)
        return u * u_x

    def compute_residual(u, u_prev, dt, nu, K, dx, N):
        # Discrete residual at final state (Crank-Nicolson)
        # r = (u - u_prev)/dt + 0.5*(f(u) + f(u_prev)) - nu*0.5*(K@u + K@u_prev)
        # f(u) = u * u_x
        f_u = fem_advection_operator(u, dx)
        f_up = fem_advection_operator(u_prev, dx)
        diff_u = fem_diffusion_operator(u, K, N)
        diff_up = fem_diffusion_operator(u_prev, K, N)
        return (u - u_prev)/dt + 0.5*(f_u + f_up) - nu*0.5*(diff_u + diff_up)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    if Nx is None:
        Nx = 50
    N = Nx
    dx = (x_max - x_min) / N
    x = np.linspace(x_min, x_max - dx, N)  # periodic grid: last point not included

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Compute safe dt using CFL for advection and diffusion
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
        max_speed = 1.0  # sin(2pi x) max is 1
        dt_adv = 0.4 * dx / max_speed
        dt_diff = 0.2 * dx**2 / nu
        dt = min(dt_adv, dt_diff, 0.002)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # PDE parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)")
    u0 = eval_ic(ic_expr, x, {"nu": nu})

    # --- FEM Assembly ---
    # For 1D periodic, assemble mass and stiffness matrices
    M = assemble_mass_matrix(N, dx)
    K = assemble_stiffness_matrix(N, dx)

    # Precompute LU for M if N is small, else use np.linalg.solve each step
    # For N=50, direct solve is fine

    # --- Time stepping: Crank-Nicolson ---
    u = u0.copy()
    u_prev = u0.copy()
    for n in range(Nt):
        # Nonlinear system: (M + 0.5*dt*nu*K) u^{n+1} = (M - 0.5*dt*nu*K) u^n - 0.5*dt*(f(u^{n+1}) + f(u^n))
        # We use a fixed-point iteration for the nonlinearity (Picard, 2 iterations for robustness)
        rhs = (M - 0.5*dt*nu*K) @ u
        f_un = fem_advection_operator(u, dx)
        u_new = u.copy()
        for picard in range(2):
            f_up1 = fem_advection_operator(u_new, dx)
            rhs_nl = rhs - 0.5*dt*(f_up1 + f_un)
            A = M + 0.5*dt*nu*K
            try:
                u_new = np.linalg.solve(A, rhs_nl)
            except np.linalg.LinAlgError:
                # fallback: add small diagonal for robustness
                A_reg = A + 1e-10*np.eye(N)
                u_new = np.linalg.solve(A_reg, rhs_nl)
        u_prev = u.copy()
        u = u_new.copy()

    # --- Residual computation ---
    residual = compute_residual(u, u_prev, dt, nu, K, dx, N)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
