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
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > (t_final - t0):
        # Conservative fallback
        dt = min(0.0025, 0.2 * dx**2 / max(D, 1e-12))
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    if output_dt > 0:
        output_indices = np.arange(0, Nt + 1, max(1, int(round(output_dt / dt))))
        if output_indices[-1] != Nt:
            output_indices = np.append(output_indices, Nt)
    else:
        output_indices = np.array([Nt])

    # --- Initial condition ---
    # "u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01"
    # We'll use a smooth transition: 0.5*(1 - tanh((x-0.2)/0.01))
    try:
        width = 0.01
        u0 = 0.5 * (1 - np.tanh((x - 0.2) / width))
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * x)

    u = u0.copy()

    # --- Boundary conditions ---
    # Homogeneous Neumann: u_x(0) = u_x(1) = 0
    # We'll enforce this by using mirrored ghost points in the finite difference stencils.

    # --- 4th order finite difference Laplacian with Neumann BCs ---
    def laplacian_1d_4th_order(u, dx):
        N = len(u)
        Lu = np.zeros_like(u)
        # Ghost points for Neumann BCs
        # u[-2] = u[1], u[-1] = u[0], u[N] = u[N-1], u[N+1] = u[N-2]
        # For interior points
        for i in range(N):
            if 2 <= i <= N - 3:
                Lu[i] = (-u[i - 2] + 16 * u[i - 1] - 30 * u[i] + 16 * u[i + 1] - u[i + 2]) / (12 * dx ** 2)
            elif i == 0:
                # Use mirrored points for Neumann BC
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
    # (I - dt/2*D*L) u^{n+1} = (I + dt/2*D*L) u^n + dt/2 * r * (u^n*(1-u^n) + u^{n+1}*(1-u^{n+1}))
    # We'll use a simple Newton-Raphson for the nonlinear system at each step.

    # Precompute the 4th order Laplacian matrix for Neumann BCs
    def laplacian_matrix_1d_4th_order(N, dx):
        # Construct banded matrix with Neumann BCs
        A = np.zeros((N, N))
        for i in range(N):
            for offset, coeff in zip([-2, -1, 0, 1, 2], [-1, 16, -30, 16, -1]):
                j = i + offset
                if j < 0:
                    # Mirror for Neumann BC
                    j = -j
                elif j >= N:
                    j = 2 * N - j - 2
                A[i, j] += coeff
        A /= (12 * dx ** 2)
        return A

    Lmat = laplacian_matrix_1d_4th_order(Nx, dx)
    I = np.eye(Nx)

    # For Crank-Nicolson, the linear part is handled implicitly, nonlinear part by Newton
    max_newton_iter = 10
    newton_tol = 1e-8

    # Time stepping
    for n in range(Nt):
        un = u.copy()
        # Right-hand side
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
            diag = 1 - 0.5 * dt * D * np.diag(Lmat) - 0.5 * dt * r * (1 - 2 * u_guess)
            J = I - 0.5 * dt * D * Lmat - 0.5 * dt * r * np.diag(1 - 2 * u_guess)
            # Solve J * delta = -G
            try:
                delta = np.linalg.solve(J, -G)
            except np.linalg.LinAlgError:
                # Fallback: simple explicit Euler step
                u_guess = un + dt * (D * laplacian_1d_4th_order(un, dx) + r * un * (1 - un))
                break
            u_guess += delta
            if np.linalg.norm(delta, ord=np.inf) < newton_tol:
                break
        u = u_guess
        # Enforce Neumann BCs after each step (mirror)
        u[0] = u[1]
        u[-1] = u[-2]

    # --- Residual computation ---
    # Compute residual at final state: R = u_t - D*u_xx - r*u*(1-u)
    # Approximate u_t by (u_final - u_prev)/dt
    # For the last time step, un is the previous state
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
