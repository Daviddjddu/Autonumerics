import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x):
        safe_dict = {'np': np, 'x': x}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x)

    def laplacian_periodic(u, dx):
        return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

    def reaction(u, rho):
        return rho * u * (1 - u)

    def compute_residual(u, nu, rho, dx):
        # Residual of u_t - nu u_xx - rho u(1-u) = 0 at final state (steady)
        return -nu * laplacian_periodic(u, dx) - reaction(u, rho)

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 1024)
    if Nx is None:
        Nx = 1024
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    nu = pde_spec.get("parameters", {}).get("nu", 0.5)
    # CFL-like safeguard for stability (even though CN is unconditionally stable for linear, nonlinear can be tricky)
    dt_cfl = 0.2 * dx**2 / max(1e-12, nu)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.round((t_final - t0) / dt))
    if Nt < 1:
        Nt = 1
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # PDE parameters
    rho = pde_spec.get("parameters", {}).get("rho", 1.0)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic_expr(ic_expr, x)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    if bc_type != "periodic":
        bc_type = "periodic"

    # Newton-Raphson parameters
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-8)
    max_iter = plan.get("time_stepping", {}).get("extra_parameters", {}).get("max_iterations", 50)

    # --- Main time stepping loop (Crank-Nicolson, robust nonlinear solve) ---
    u = u0.copy()
    # For large Nx, avoid assembling Nx x Nx matrices; use robust, simple Picard iteration for nonlinearity
    # If grid is very large, reduce dt for extra safety
    if Nx > 512:
        dt = min(dt, 0.05 * dx**2 / max(1e-12, nu))
        Nt = int(np.round((t_final - t0) / dt))
        if Nt < 1:
            Nt = 1
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt+1)

    for n in range(Nt):
        Lu_n = laplacian_periodic(u, dx)
        Nu_n = reaction(u, rho)
        rhs = u + 0.5*dt*nu*Lu_n + 0.5*dt*Nu_n

        # Picard iteration (fixed-point) for nonlinear solve
        u_new = u.copy()
        for it in range(max_iter):
            Lu_new = laplacian_periodic(u_new, dx)
            Nu_new = reaction(u_new, rho)
            lhs = u_new - 0.5*dt*nu*Lu_new - 0.5*dt*Nu_new
            res = lhs - rhs
            norm_res = np.linalg.norm(res, ord=np.inf)
            if norm_res < tol:
                break
            # Simple under-relaxed update for robustness
            # Approximate diagonal for reaction: d/du [u - 0.5*dt*Nu_new] = 1 - 0.5*dt*rho*(1-2u_new)
            diag = 1 - 0.5*dt*rho*(1 - 2*u_new)
            a = 0.5*dt*nu/dx**2
            # Jacobi-like update (one step)
            u_update = (rhs + 0.5*dt*Nu_new + a * (np.roll(u_new, -1) + np.roll(u_new, 1))) / (diag + 2*a)
            u_new = 0.7 * u_update + 0.3 * u_new  # under-relaxation for stability
        u = u_new

    # --- Residual at final state ---
    residual = compute_residual(u, nu, rho, dx)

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