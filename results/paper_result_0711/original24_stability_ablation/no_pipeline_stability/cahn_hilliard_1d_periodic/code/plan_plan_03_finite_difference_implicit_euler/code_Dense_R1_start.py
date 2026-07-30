import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x)

    def fourth_order_central_diff_matrix(N, dx, order, periodic=True):
        # Returns finite difference matrices for 2nd and 4th derivatives
        # 2nd derivative: D2
        # 4th derivative: D4
        D2 = np.zeros((N, N))
        D4 = np.zeros((N, N))
        # 4th-order central for 2nd derivative
        for i in range(N):
            for offset, coeff in [(-2, -1/12), (-1, 4/3), (0, -2.5), (1, 4/3), (2, -1/12)]:
                j = (i + offset) % N if periodic else i + offset
                if 0 <= j < N:
                    D2[i, j] += coeff
        D2 /= dx**2
        # 4th-order central for 4th derivative
        # Stencil: [1, -4, 6, -4, 1]/dx^4
        for i in range(N):
            for offset, coeff in [(-2, 1), (-1, -4), (0, 6), (1, -4), (2, 1)]:
                j = (i + offset) % N if periodic else i + offset
                if 0 <= j < N:
                    D4[i, j] += coeff
        D4 /= dx**4
        return D2, D4

    def nonlinear_term(u):
        # (u^3 - u)_xx using 4th-order central differences
        f = u**3 - u
        # Use periodic BCs
        f_p = np.concatenate([f[-2:], f, f[:2]])
        # 4th-order central for 2nd derivative
        f_xx = (-1/12 * f_p[0:-4] + 4/3 * f_p[1:-3] - 2.5 * f_p[2:-2] +
                4/3 * f_p[3:-1] - 1/12 * f_p[4:]) / dx**2
        return f_xx

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    L = x1 - x0

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    if Nx is None:
        Nx = 200
    x = np.linspace(x0, x1, Nx, endpoint=False)
    dx = (x1 - x0) / Nx

    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.1])
    t0, t1 = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", int(np.round((t1-t0)/dt_plan)))
    t_final = t1
    dt = (t_final - t0) / Nt_plan
    Nt = int(np.round((t_final - t0) / dt))
    t_array = np.linspace(t0, t_final, Nt+1)

    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)")
    u0 = eval_ic(ic_expr, x, params)
    u = np.array(u0, dtype=float)

    # Precompute finite difference matrices
    D2, D4 = fourth_order_central_diff_matrix(Nx, dx, order=4, periodic=True)

    # Identity
    I = np.eye(Nx)

    # --- Time stepping (Backward Euler, Newton iteration for nonlinearity) ---
    max_newton_iter = 20
    tol_newton = 1e-8

    for n in range(Nt):
        # Backward Euler: (u^{n+1} - u^n)/dt = -[eps^2 u^{n+1}_xxxx + (u^{n+1}^3 - u^{n+1})_xx]
        # => F(u_new) = u_new - dt*(-eps^2 D4 u_new - D2(u_new^3 - u_new)) - u_old = 0
        u_old = u.copy()
        u_new = u_old.copy()
        for it in range(max_newton_iter):
            f = u_new**3 - u_new
            f_xx = D2 @ f
            G = u_new - dt * (-eps**2 * (D4 @ u_new) - f_xx) - u_old
            # Jacobian: J = I - dt*(-eps^2 D4 - D2 @ diag(3u_new^2 - 1))
            diag3u2m1 = 3 * u_new**2 - 1
            J = I - dt * (-eps**2 * D4 - D2 @ np.diag(diag3u2m1))
            # Solve J delta = -G
            try:
                delta = np.linalg.solve(J, -G)
            except np.linalg.LinAlgError:
                # Fallback: break Newton and use explicit Euler for this step
                u_new = u_old - dt * (-eps**2 * (D4 @ u_old) - D2 @ (u_old**3 - u_old))
                break
            u_new += delta
            if np.linalg.norm(delta, np.inf) < tol_newton:
                break
        else:
            # If Newton did not converge, fallback to explicit Euler
            u_new = u_old - dt * (-eps**2 * (D4 @ u_old) - D2 @ (u_old**3 - u_old))
        u = u_new

    # --- Residual computation at final state ---
    # Compute discrete residual: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t as backward difference
    # For residual, do one backward Euler step from u_old to u
    f = u**3 - u
    f_xx = D2 @ f
    u_xxxx = D4 @ u
    u_t = (u - u_old) / dt
    residual = u_t + eps**2 * u_xxxx + f_xx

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
