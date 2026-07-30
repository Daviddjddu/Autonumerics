import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 1e-4))
    r = float(params.get("r", 100.0))

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1

    # --- Stability check and dt selection ---
    # For stiff Fisher-KPP, even with CN, nonlinear Newton can be unstable for large dt.
    # Use a smaller dt for robustness.
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # For explicit Euler, CFL: dt < dx^2/(2D)
    # For CN, nonlinear, still need small dt for stiff reaction
    dt_cfl = 0.2 * dx**2 / max(D, 1e-12)
    dt_safe = min(0.0002, dt_cfl)
    if dt_plan is None or dt_plan > (t_final - t0) or dt_plan > dt_safe:
        dt = dt_safe
    else:
        dt = dt_plan
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    # "u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01"
    try:
        width = 0.01
        u0 = 0.5 * (1 - np.tanh((x - 0.2) / width))
    except Exception:
        u0 = np.sin(np.pi * x)
    u = u0.copy()

    # --- Helper: 4th order finite difference Laplacian with Neumann BCs ---
    def laplacian_1d_4th_order(u, dx):
        N = len(u)
        Lu = np.zeros_like(u)
        # Neumann BCs via mirrored points
        for i in range(N):
            if 2 <= i <= N - 3:
                Lu[i] = (-u[i - 2] + 16 * u[i - 1] - 30 * u[i] + 16 * u[i + 1] - u[i + 2]) / (12 * dx ** 2)
            elif i == 0:
                u_m2 = u[2]
                u_m1 = u[1]
                u_p1 = u[1]
                u_p2 = u[2]
                Lu[i] = (-u_m2 + 16 * u_m1 - 30 * u[i] + 16 * u_p1 - u_p2) / (12 * dx ** 2)
            elif i == 1:
                u_m2 = u[1]
                u_m1 = u[0]
                u_p1 = u[2]
                u_p2 = u[3]
                Lu[i] = (-u_m2 + 16 * u_m1 - 30 * u[i] + 16 * u_p1 - u_p2) / (12 * dx ** 2)
            elif i == N - 2:
                u_m2 = u[N - 4]
                u_m1 = u[N - 3]
                u_p1 = u[N - 1]
                u_p2 = u[N - 1]
                Lu[i] = (-u_m2 + 16 * u_m1 - 30 * u[i] + 16 * u_p1 - u_p2) / (12 * dx ** 2)
            elif i == N - 1:
                u_m2 = u[N - 3]
                u_m1 = u[N - 2]
                u_p1 = u[N - 2]
                u_p2 = u[N - 3]
                Lu[i] = (-u_m2 + 16 * u_m1 - 30 * u[i] + 16 * u_p1 - u_p2) / (12 * dx ** 2)
        return Lu

    # --- Crank-Nicolson time stepping with Newton iteration for nonlinearity ---
    # For robustness, use a smaller dt and limit Newton iterations.
    max_newton_iter = 8
    newton_tol = 1e-7

    I = np.eye(Nx)

    # Precompute Laplacian matrix for linear solve (for Newton Jacobian)
    def laplacian_matrix_1d_4th_order(N, dx):
        A = np.zeros((N, N))
        for i in range(N):
            for offset, coeff in zip([-2, -1, 0, 1, 2], [-1, 16, -30, 16, -1]):
                j = i + offset
                if j < 0:
                    j = -j
                elif j >= N:
                    j = 2 * N - j - 2
                A[i, j] += coeff
        A /= (12 * dx ** 2)
        return A

    Lmat = laplacian_matrix_1d_4th_order(Nx, dx)

    # Time stepping
    for n in range(Nt):
        un = u.copy()
        Lu_n = Lmat @ un
        f_n = r * un * (1 - un)
        rhs = un + 0.5 * dt * (D * Lu_n + f_n)

        # Newton iteration for u^{n+1}
        u_guess = un.copy()
        for k in range(max_newton_iter):
            Lu_guess = Lmat @ u_guess
            f_guess = r * u_guess * (1 - u_guess)
            G = u_guess - 0.5 * dt * D * Lu_guess - 0.5 * dt * f_guess - rhs
            # Jacobian: dG/du
            J = I - 0.5 * dt * D * Lmat - 0.5 * dt * r * np.diag(1 - 2 * u_guess)
            try:
                delta = np.linalg.solve(J, -G)
            except np.linalg.LinAlgError:
                # Fallback: explicit Euler step
                u_guess = un + dt * (D * laplacian_1d_4th_order(un, dx) + r * un * (1 - un))
                break
            u_guess += delta
            if np.linalg.norm(delta, ord=np.inf) < newton_tol:
                break
        u = u_guess
        # Enforce Neumann BCs after each step (mirror)
        u[0] = u[1]
        u[-1] = u[-2]
        # Clamp to [0, 1] for robustness (Fisher-KPP)
        u = np.clip(u, 0.0, 1.0)

    # --- Residual computation ---
    # Compute residual at final state: R = u_t - D*u_xx - r*u*(1-u)
    # Approximate u_t by (u_final - u_prev)/dt
    u_final = u.copy()
    Lu_final = laplacian_1d_4th_order(u_final, dx)
    f_final = r * u_final * (1 - u_final)
    u_t_approx = (u_final - un) / dt
    residual = u_t_approx - D * Lu_final - f_final

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }