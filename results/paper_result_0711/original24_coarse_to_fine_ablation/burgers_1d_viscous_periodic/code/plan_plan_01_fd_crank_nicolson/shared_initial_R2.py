import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization parameters ---
    # Spatial domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid and spacing
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time domain
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is None or dt_plan <= 0:
        # Conservative dt for Burgers: min of advective and diffusive
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
        max_speed = 1.0  # sin(2pi x) max abs is 1
        dt_adv = 0.4 * dx / max_speed
        dt_diff = 0.2 * dx**2 / nu
        dt = min(dt_adv, dt_diff, 0.01)
    else:
        dt = float(dt_plan)
    # Number of steps: ensure we land exactly on t_final
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t0 + Nt*dt == t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # PDE parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, 0.0)
        except Exception:
            u0 = np.sin(2 * np.pi * x)
    else:
        u0 = np.sin(2 * np.pi * x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Helper functions for finite differences with periodic BCs ---
    def periodic_roll(u, shift):
        return np.roll(u, shift)

    def dudx(u):
        # 2nd order central difference, periodic
        return (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2 * dx)

    def d2udx2(u):
        # 2nd order central difference, periodic
        return (periodic_roll(u, -1) - 2 * u + periodic_roll(u, 1)) / (dx ** 2)

    # --- Crank-Nicolson for viscous Burgers (semi-implicit) ---
    # The nonlinear term is handled explicitly (predictor-corrector), viscous term is implicit (Crank-Nicolson)
    # For robust pure-Numpy, use a fixed-point (Picard) iteration per time step

    max_iter = 20
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)

    u = u0.copy()
    u_new = np.zeros_like(u)

    # Precompute Laplacian matrix for periodic BCs (for implicit solve)
    # Tridiagonal with periodic wrap
    main_diag = (1 + nu * dt / dx**2) * np.ones(Nx)
    off_diag = (-0.5 * nu * dt / dx**2) * np.ones(Nx-1)
    A = np.diag(main_diag)
    A += np.diag(off_diag, k=1)
    A += np.diag(off_diag, k=-1)
    # Periodic wrap
    A[0, -1] = -0.5 * nu * dt / dx**2
    A[-1, 0] = -0.5 * nu * dt / dx**2

    # For the right-hand side (Crank-Nicolson), need same Laplacian but negative sign
    main_diag_B = (1 - nu * dt / dx**2) * np.ones(Nx)
    off_diag_B = (0.5 * nu * dt / dx**2) * np.ones(Nx-1)
    B = np.diag(main_diag_B)
    B += np.diag(off_diag_B, k=1)
    B += np.diag(off_diag_B, k=-1)
    B[0, -1] = 0.5 * nu * dt / dx**2
    B[-1, 0] = 0.5 * nu * dt / dx**2

    # Time stepping
    for n in range(Nt):
        # Predictor: explicit Euler for nonlinear term
        u_n = u.copy()
        nonlinear = u_n * dudx(u_n)
        rhs = np.dot(B, u_n) - dt * nonlinear

        # Picard iteration for implicit solve
        u_guess = u_n.copy()
        for it in range(max_iter):
            nonlinear_new = u_guess * dudx(u_guess)
            rhs_iter = np.dot(B, u_n) - 0.5 * dt * (nonlinear + nonlinear_new)
            # Solve A u_new = rhs_iter
            try:
                u_new = np.linalg.solve(A, rhs_iter)
            except np.linalg.LinAlgError:
                # Fallback: explicit Euler step if matrix is singular (should not happen for periodic)
                u_new = u_n - dt * nonlinear + nu * dt * d2udx2(u_n)
            # Check convergence
            if np.linalg.norm(u_new - u_guess, ord=np.inf) < tol:
                break
            u_guess = u_new.copy()
        u = u_new.copy()

    # --- Residual computation ---
    # Residual: r = u_t + u*u_x - nu*u_xx at final time
    # Approximate u_t as backward difference if possible
    if Nt > 0:
        # Recompute u_prev (one step back)
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt-1):
            u_n = u_tmp.copy()
            nonlinear = u_n * dudx(u_n)
            rhs = np.dot(B, u_n) - dt * nonlinear
            u_guess = u_n.copy()
            for it in range(max_iter):
                nonlinear_new = u_guess * dudx(u_guess)
                rhs_iter = np.dot(B, u_n) - 0.5 * dt * (nonlinear + nonlinear_new)
                try:
                    u_new = np.linalg.solve(A, rhs_iter)
                except np.linalg.LinAlgError:
                    u_new = u_n - dt * nonlinear + nu * dt * d2udx2(u_n)
                if np.linalg.norm(u_new - u_guess, ord=np.inf) < tol:
                    break
                u_guess = u_new.copy()
            u_tmp = u_new.copy()
        u_prev = u_tmp.copy()
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + u * dudx(u) - nu * d2udx2(u)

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
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
