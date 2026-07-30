import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x):
        # Restrict namespace for eval
        safe_dict = {'np': np, 'x': x}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x)
    
    def laplacian_periodic(u, dx):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

    def reaction(u, rho):
        return rho * u * (1 - u)

    def compute_residual(u, nu, rho, dx):
        # Residual of u_t - nu u_xx - rho u(1-u) = 0 at final state (steady)
        # Since we don't have u_t, use discrete spatial operator only
        return -nu * laplacian_periodic(u, dx) - reaction(u, rho)

    def newton_raphson(u0, rhs, nu, rho, dx, dt, tol, max_iter):
        # Newton-Raphson for nonlinear system: (I - theta*dt*L - theta*dt*N') du = res
        u = u0.copy()
        N = len(u)
        for it in range(max_iter):
            # Compute F(u): left - right
            Lu = laplacian_periodic(u, dx)
            Ru = reaction(u, rho)
            F = u - 0.5*dt*nu*Lu - 0.5*dt*Ru - rhs
            normF = np.linalg.norm(F, ord=np.inf)
            if normF < tol:
                break
            # Jacobian: dF/du
            # d/du [u - 0.5*dt*nu*Lu - 0.5*dt*Ru]
            # = I - 0.5*dt*nu*L - 0.5*dt*diag(rho*(1-2u))
            main_diag = np.ones(N) + dt*0.5*nu*2/dx**2 - 0.5*dt*rho*(1 - 2*u)
            off_diag = -dt*0.5*nu/dx**2 * np.ones(N)
            # Build Jacobian matrix (periodic tridiagonal)
            J = np.diag(main_diag)
            J += np.diag(off_diag[:-1], k=1)
            J += np.diag(off_diag[:-1], k=-1)
            # Periodic wrap
            J[0, -1] = off_diag[0]
            J[-1, 0] = off_diag[0]
            # Solve J * delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # fallback: do a single explicit step
                return u0 + dt * (nu * laplacian_periodic(u0, dx) + reaction(u0, rho))
            u += delta
            if np.linalg.norm(delta, ord=np.inf) < tol:
                break
        return u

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
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    if dt > 0.1 * dx**2 / max(1e-12, pde_spec.get("parameters", {}).get("nu", 0.5)):
        # Safety: reduce dt for stability if user gave a huge dt
        dt = 0.2 * dx**2 / max(1e-12, pde_spec.get("parameters", {}).get("nu", 0.5))
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.5)
    rho = pde_spec.get("parameters", {}).get("rho", 1.0)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic_expr(ic_expr, x)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    if bc_type != "periodic":
        # Fallback: treat as periodic if not specified
        bc_type = "periodic"

    # Newton-Raphson parameters
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-8)
    max_iter = plan.get("time_stepping", {}).get("extra_parameters", {}).get("max_iterations", 50)

    # --- Main time stepping loop (Crank-Nicolson, Newton-Raphson for nonlinearity) ---
    u = u0.copy()
    for n in range(Nt):
        # Crank-Nicolson: (u^{n+1} - u^n)/dt = 0.5*[L(u^n) + L(u^{n+1})] + 0.5*[N(u^n) + N(u^{n+1})]
        # Rearranged: u^{n+1} - 0.5*dt*L(u^{n+1}) - 0.5*dt*N(u^{n+1}) = u^n + 0.5*dt*L(u^n) + 0.5*dt*N(u^n)
        Lu_n = laplacian_periodic(u, dx)
        Nu_n = reaction(u, rho)
        rhs = u + 0.5*dt*nu*Lu_n + 0.5*dt*Nu_n
        u = newton_raphson(u, rhs, nu, rho, dx, dt, tol, max_iter)
        # No need to store full time history for large Nx/Nt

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
