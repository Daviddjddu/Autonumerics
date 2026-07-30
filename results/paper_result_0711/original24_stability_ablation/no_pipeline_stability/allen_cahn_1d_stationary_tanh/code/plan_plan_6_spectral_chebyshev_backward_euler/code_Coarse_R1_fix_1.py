import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def cheb(N, a, b):
        if N == 1:
            x = np.array([0.])
            D = np.zeros((1, 1))
            return x, D
        k = np.arange(0, N)
        x = np.cos(np.pi * k / (N - 1))
        x = 0.5 * (b - a) * x + 0.5 * (b + a)
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x, (N, 1)).T
        dX = X - X.T + np.eye(N)
        D = (np.outer(c, 1 / c)) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Scale for [a,b]
        D = 2.0 / (b - a) * D
        return x, D

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [-1.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [-1.0, 1.0])[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64

    # Chebyshev collocation points and differentiation matrix
    x, D = cheb(Nx, x_min, x_max)
    D2 = np.dot(D, D)  # Second derivative matrix

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    eps = params.get("eps", 0.05)

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Reduce dt for stability (Allen-Cahn is stiff, especially with small eps)
    dt_min = 0.0001
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_min:
            dt = dt_min
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_min:
            dt = dt_min
            Nt = int(np.round((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_min
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": x, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.tanh(x / (np.sqrt(2) * eps))
    except Exception:
        u0 = np.tanh(x / (np.sqrt(2) * eps))
    u = np.array(u0, dtype=float).flatten()

    # --- Dirichlet boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Evaluate boundary values at x=-1 and x=1
    try:
        bc_left = eval(bc_vals.get("x=-1", "np.tanh(-1/(np.sqrt(2)*eps))"), {"__builtins__": {}}, {"np": np, "eps": eps})
    except Exception:
        bc_left = np.tanh(-1 / (np.sqrt(2) * eps))
    try:
        bc_right = eval(bc_vals.get("x=1", "np.tanh(1/(np.sqrt(2)*eps))"), {"__builtins__": {}}, {"np": np, "eps": eps})
    except Exception:
        bc_right = np.tanh(1 / (np.sqrt(2) * eps))

    # Indices for boundaries
    i_left = 0
    i_right = Nx - 1

    # --- Precompute matrices for backward Euler ---
    # The Allen-Cahn equation: u_t = eps^2 u_xx + u - u^3
    # Backward Euler: (I - dt*eps^2*D2 - dt*I) u^{n+1} = u^n + dt*(u^{n+1})^3
    # Nonlinear, so use simple fixed-point iteration per time step

    I = np.eye(Nx)
    L = eps ** 2 * D2 + I  # Linear part: eps^2 u_xx + u
    A = I - dt * L         # (I - dt*eps^2*D2 - dt*I)
    # For Dirichlet BCs, rows 0 and -1 are replaced

    # --- Time stepping loop ---
    u_hist = None  # Only store final state
    for n in range(Nt):
        # Fixed-point iteration for nonlinear solve
        u_new = u.copy()
        max_iter = 30
        tol = 1e-10
        for it in range(max_iter):
            u_prev = u_new.copy()
            # Nonlinear term at new time: -dt * (u_new)^3
            # To avoid overflow, clip u_new to reasonable range
            u_new_clip = np.clip(u_new, -5.0, 5.0)
            rhs = u + dt * (u_new_clip ** 3)
            # Impose Dirichlet BCs in rhs
            rhs[i_left] = bc_left
            rhs[i_right] = bc_right
            # Build system matrix with Dirichlet BCs
            A_bc = A.copy()
            A_bc[i_left, :] = 0.0
            A_bc[i_left, i_left] = 1.0
            A_bc[i_right, :] = 0.0
            A_bc[i_right, i_right] = 1.0
            # Solve linear system
            try:
                u_new = np.linalg.solve(A_bc, rhs)
            except np.linalg.LinAlgError:
                # Fallback: simple explicit Euler step if matrix is singular
                u_new = u + dt * (eps ** 2 * (D2 @ u) + u - u ** 3)
                u_new[i_left] = bc_left
                u_new[i_right] = bc_right
                break
            # Check convergence
            if np.linalg.norm(u_new - u_prev, np.inf) < tol:
                break
        # Impose Dirichlet BCs
        u[i_left] = bc_left
        u[i_right] = bc_right
        u = u_new
        u[i_left] = bc_left
        u[i_right] = bc_right

    # --- Residual computation ---
    # Residual: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t with backward difference
    # For the last step, u_t ≈ (u - u_prev) / dt
    # We'll do one more backward Euler step to get u_prev
    u_prev = u.copy()
    # One step backward in time
    # Fixed-point iteration for previous step
    u_old = u.copy()
    for it in range(10):
        u_prev_old = u_old.copy()
        u_old_clip = np.clip(u_old, -5.0, 5.0)
        rhs = u - dt * (u_old_clip ** 3)
        rhs[i_left] = bc_left
        rhs[i_right] = bc_right
        A_bc = A.copy()
        A_bc[i_left, :] = 0.0
        A_bc[i_left, i_left] = 1.0
        A_bc[i_right, :] = 0.0
        A_bc[i_right, i_right] = 1.0
        try:
            u_old = np.linalg.solve(A_bc, rhs)
        except np.linalg.LinAlgError:
            u_old = u - dt * (eps ** 2 * (D2 @ u) + u - u ** 3)
            u_old[i_left] = bc_left
            u_old[i_right] = bc_right
            break
        if np.linalg.norm(u_old - u_prev_old, np.inf) < 1e-10:
            break
    u_prev = u_old
    u_t_approx = (u - u_prev) / dt
    u_clip = np.clip(u, -5.0, 5.0)
    residual = u_t_approx - (eps ** 2 * (D2 @ u) + u - u_clip ** 3)
    # Impose Dirichlet BCs in residual
    residual[i_left] = 0.0
    residual[i_right] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }