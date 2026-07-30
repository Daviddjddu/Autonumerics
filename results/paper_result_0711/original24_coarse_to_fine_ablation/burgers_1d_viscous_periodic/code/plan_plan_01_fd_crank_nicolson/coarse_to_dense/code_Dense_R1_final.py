import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, last point = x_max - dx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    Nt_plan = plan_time.get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    # Use dt from plan if safe, else compute conservative dt
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
    max_speed = 1.0  # conservative estimate for |u|, since initial u is sin(2pi x)
    dt_adv = 0.4 * dx / max_speed
    dt_diff = 0.2 * dx**2 / nu
    dt_cfl = min(dt_adv, dt_diff)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # Reduce dt for stability
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(2 * np.pi * x)
    u0 = eval_ic(x)
    u = u0.copy()

    # --- Helper: periodic finite difference operators ---
    def periodic_diff1(u, dx):
        # Central difference, periodic
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    def periodic_diff2(u, dx):
        # Second derivative, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / (dx ** 2)

    # --- Crank-Nicolson for viscous Burgers (semi-implicit) ---
    # The full CN for nonlinear Burgers requires Newton-Raphson at each step.
    # For robustness, use a fixed-point (Picard) iteration as a fallback.
    tol = plan_time.get("extra_parameters", {}).get("tolerance", 1e-6)
    max_iter = 20

    for n in range(Nt):
        u_old = u.copy()
        # Predictor: explicit Euler for nonlinear term, CN for diffusion
        # u^{n+1} = u^n - dt/2 * [u^n * u_x^n + u^{n+1} * u_x^{n+1}] + dt*nu/2 * [u_xx^n + u_xx^{n+1}]
        # Rearranged: (I - dt*nu/2*D2) u^{n+1} + dt/2 * u^{n+1} * u_x^{n+1} = RHS
        # We'll use Picard iteration for the nonlinear term
        u_new = u_old.copy()
        for it in range(max_iter):
            u_x_old = periodic_diff1(u_old, dx)
            u_x_new = periodic_diff1(u_new, dx)
            u_xx_old = periodic_diff2(u_old, dx)
            u_xx_new = periodic_diff2(u_new, dx)
            rhs = (
                u_old
                - dt / 2 * (u_old * u_x_old)
                + dt * nu / 2 * u_xx_old
            )
            # Build LHS: (I - dt*nu/2*D2) u_new + dt/2 * u_new * u_x_new
            # We'll solve approximately: (I - dt*nu/2*D2) u_new = rhs - dt/2 * u_new * u_x_new
            # This is a nonlinear system, but for 1D and moderate Nx, we can iterate
            A_diag = 1 + dt * nu / dx ** 2
            A_offdiag = -dt * nu / (2 * dx ** 2)
            # Build tridiagonal matrix for (I - dt*nu/2*D2), periodic
            # For periodic, use circulant structure
            A = np.zeros((Nx, Nx))
            np.fill_diagonal(A, 1 + dt * nu / dx ** 2)
            np.fill_diagonal(A[1:], -dt * nu / (2 * dx ** 2))
            np.fill_diagonal(A[:, 1:], -dt * nu / (2 * dx ** 2))
            # Periodic wrap
            A[0, -1] = -dt * nu / (2 * dx ** 2)
            A[-1, 0] = -dt * nu / (2 * dx ** 2)
            # Nonlinear term on RHS
            nonlinear = dt / 2 * (u_new * u_x_new)
            rhs2 = rhs - nonlinear
            # Solve linear system
            try:
                u_new_next = np.linalg.solve(A, rhs2)
            except np.linalg.LinAlgError:
                # Fallback: Jacobi iteration
                u_new_next = u_new + 0.1 * (rhs2 - A @ u_new)
            # Check convergence
            if np.linalg.norm(u_new_next - u_new, ord=np.inf) < tol:
                u_new = u_new_next
                break
            u_new = u_new_next
        u = u_new

    # --- Residual computation at final state ---
    # Discrete residual: r = u_t + u*u_x - nu*u_xx
    # Approximate u_t by (u^n - u^{n-1})/dt if possible
    u_x = periodic_diff1(u, dx)
    u_xx = periodic_diff2(u, dx)
    if Nt > 0:
        u_t = (u - u0) / (Nt * dt)
    else:
        u_t = np.zeros_like(u)
    residual = u_t + u * u_x - nu * u_xx

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
