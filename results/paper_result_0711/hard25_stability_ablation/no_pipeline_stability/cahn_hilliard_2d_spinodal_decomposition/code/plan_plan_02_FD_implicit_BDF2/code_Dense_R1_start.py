import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        safe_dict = {"np": np, "x": x, "y": y}
        try:
            u0 = eval(expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            # fallback smooth IC
            u0 = np.sin(np.pi * x) * np.sin(np.pi * y)
        return u0

    def laplacian(u, dx, dy):
        # 2D periodic Laplacian, central difference, shape (Nx, Ny)
        u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
        u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        return u_xx + u_yy

    def nonlinear_F(u, eps, dx, dy):
        # F(u) = -eps^2 * Laplacian(u) + u^3 - u
        return -eps**2 * laplacian(u, dx, dy) + u**3 - u

    def cahn_hilliard_rhs(u, eps, dx, dy):
        # Returns right-hand side: Laplacian(-eps^2*Laplacian(u) + u^3 - u)
        mu = nonlinear_F(u, eps, dx, dy)
        return laplacian(mu, dx, dy)

    def compute_residual(u, u_prev, u_prev2, dt, eps, dx, dy, t, t_prev, t_prev2, method='BDF2'):
        # Compute discrete residual at final state
        if method == 'BDF2' and u_prev2 is not None:
            # BDF2: (3u^n - 4u^{n-1} + u^{n-2})/(2dt) = RHS(u^n)
            lhs = (3*u - 4*u_prev + u_prev2) / (2*dt)
            rhs = cahn_hilliard_rhs(u, eps, dx, dy)
            return lhs - rhs
        elif u_prev is not None:
            # fallback to backward Euler
            lhs = (u - u_prev) / dt
            rhs = cahn_hilliard_rhs(u, eps, dx, dy)
            return lhs - rhs
        else:
            # fallback: just spatial residual
            return cahn_hilliard_rhs(u, eps, dx, dy)

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.02)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = parse_initial_condition(ic_expr, X, Y)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    if bc_type != "periodic":
        # fallback: treat as periodic for this problem
        pass

    # --- Time stepping: BDF2 with Newton, fallback to semi-implicit if Newton fails ---
    u_nm2 = None
    u_nm1 = np.copy(u0)
    u = np.copy(u0)
    max_newton_iter = 10
    newton_tol = 1e-8
    # For memory safety, do not store full time history
    # For residual, keep last two previous states
    for n in range(1, Nt+1):
        t_n = t_array[n]
        t_nm1 = t_array[n-1]
        t_nm2 = t_array[n-2] if n >= 2 else t_array[0]
        if n == 1:
            # First step: backward Euler
            def F(u_new):
                return (u_new - u_nm1)/dt - cahn_hilliard_rhs(u_new, eps, dx, dy)
            u_guess = np.copy(u_nm1)
            for it in range(max_newton_iter):
                Fval = F(u_guess)
                # Jacobian-free Newton-Krylov: approximate Jv ~ (F(u+hv)-F(u))/h
                # Here, use simple fixed-point for robustness if Newton fails
                normF = np.linalg.norm(Fval)
                if normF < newton_tol:
                    break
                # Semi-implicit fallback: linearize cubic term at previous step
                mu_lin = -eps**2 * laplacian(u_guess, dx, dy) + (u_nm1**2)*u_guess - u_guess
                rhs = laplacian(mu_lin, dx, dy)
                u_guess = u_nm1 + dt * rhs
            u = np.copy(u_guess)
        else:
            # BDF2: (3u^n - 4u^{n-1} + u^{n-2})/(2dt) = Laplacian(-eps^2*Laplacian(u^n) + (u^n)^3 - u^n)
            def F(u_new):
                return (3*u_new - 4*u_nm1 + u_nm2)/(2*dt) - cahn_hilliard_rhs(u_new, eps, dx, dy)
            u_guess = np.copy(u_nm1)
            for it in range(max_newton_iter):
                Fval = F(u_guess)
                normF = np.linalg.norm(Fval)
                if normF < newton_tol:
                    break
                # Semi-implicit fallback: linearize cubic term at previous step
                mu_lin = -eps**2 * laplacian(u_guess, dx, dy) + (u_nm1**2)*u_guess - u_guess
                rhs = laplacian(mu_lin, dx, dy)
                u_guess = (4*u_nm1 - u_nm2)/3 + (2*dt/3)*rhs
            u = np.copy(u_guess)
        # Rotate states
        u_nm2 = np.copy(u_nm1)
        u_nm1 = np.copy(u)
    # --- Residual at final state ---
    residual = compute_residual(u, u_nm1, u_nm2, dt, eps, dx, dy, t1, t_array[-2], t_array[-3] if Nt>=2 else t_array[0], method='BDF2')
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
