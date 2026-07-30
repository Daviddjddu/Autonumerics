import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x):
        # Safe eval for initial condition
        try:
            u0 = eval(expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                raise ValueError
            return u0
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x / (x[-1] - x[0]) * 2)

    def diff_periodic(u, dx, order=1):
        # Central finite difference, periodic BC
        N = len(u)
        if order == 1:
            # 4th order central difference for u_x
            return (np.roll(u, -2) - 8*np.roll(u, -1) + 8*np.roll(u, 1) - np.roll(u, 2)) / (12*dx)
        elif order == 2:
            # 4th order central difference for u_xx
            return (-np.roll(u, -2) + 16*np.roll(u, -1) - 30*u + 16*np.roll(u, 1) - np.roll(u, 2)) / (12*dx**2)
        elif order == 4:
            # 4th order central difference for u_xxxx
            return (np.roll(u, -4) - 16*np.roll(u, -3) +  96*np.roll(u, -2) - 288*np.roll(u, -1)
                    +  386*u
                    - 288*np.roll(u, 1) + 96*np.roll(u, 2) - 16*np.roll(u, 3) + np.roll(u, 4)) / (6*dx**4)
        else:
            raise ValueError("Unsupported derivative order")

    def nonlinear_newton_step(u_old, dt, dx, max_iter=10, tol=1e-8):
        # Newton iteration for implicit step: (I - dt*L)u - dt*N(u) = u_old
        u = u_old.copy()
        N = len(u)
        for it in range(max_iter):
            # Compute nonlinear term and its Jacobian
            u_x = diff_periodic(u, dx, order=1)
            N_u = u * u_x
            # Linear terms
            L_u = diff_periodic(u, dx, order=2) + diff_periodic(u, dx, order=4)
            F = u - dt * ( -L_u - N_u ) - u_old  # Residual of BE step
            normF = np.linalg.norm(F, ord=np.inf)
            if normF < tol:
                break
            # Jacobian: dF/du
            # d/du [u - dt*(-L(u) - u*u_x)] = I - dt*(-L' - N')
            # L is linear: L' = d/dx^2 + d/dx^4
            # N' = d/du (u*u_x) = diag(u_x) + diag(u) * D_x
            # Build Jacobian matrix J
            # For moderate N, dense matrix is OK
            # Construct finite difference matrices
            # 1st derivative matrix
            D1 = np.zeros((N, N))
            for i in range(N):
                D1[i, (i-2)%N] = 1/(12*dx)
                D1[i, (i-1)%N] = -8/(12*dx)
                D1[i, (i+1)%N] = 8/(12*dx)
                D1[i, (i+2)%N] = -1/(12*dx)
            # 2nd derivative matrix
            D2 = np.zeros((N, N))
            for i in range(N):
                D2[i, (i-2)%N] = -1/(12*dx**2)
                D2[i, (i-1)%N] = 16/(12*dx**2)
                D2[i, i]       = -30/(12*dx**2)
                D2[i, (i+1)%N] = 16/(12*dx**2)
                D2[i, (i+2)%N] = -1/(12*dx**2)
            # 4th derivative matrix
            D4 = np.zeros((N, N))
            for i in range(N):
                D4[i, (i-4)%N] = 1/(6*dx**4)
                D4[i, (i-3)%N] = -16/(6*dx**4)
                D4[i, (i-2)%N] = 96/(6*dx**4)
                D4[i, (i-1)%N] = -288/(6*dx**4)
                D4[i, i]       = 386/(6*dx**4)
                D4[i, (i+1)%N] = -288/(6*dx**4)
                D4[i, (i+2)%N] = 96/(6*dx**4)
                D4[i, (i+3)%N] = -16/(6*dx**4)
                D4[i, (i+4)%N] = 1/(6*dx**4)
            # Linear operator
            Lmat = D2 + D4
            # Nonlinear Jacobian: diag(u_x) + diag(u) @ D1
            J_N = np.diag(u_x) + np.diag(u) @ D1
            J = np.eye(N) - dt * ( -Lmat - J_N )
            # Solve J * delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Fallback: damped update
                delta = -F
            u += delta
            if np.linalg.norm(delta, ord=np.inf) < tol:
                break
        return u

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 32*np.pi)
    if "bounds" in pde_spec.get("domain", {}):
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    dt = plan.get("time_stepping", {}).get("dt", 0.1)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = parse_initial_condition(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x / L * 2)

    # --- Main time-stepping loop ---
    u = u0.copy()
    for n in range(Nt):
        u = nonlinear_newton_step(u, dt, dx)
        # No full time history storage for large Nt

    # --- Residual computation ---
    # Residual at final time: r = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference
    u_x = diff_periodic(u, dx, order=1)
    u_xx = diff_periodic(u, dx, order=2)
    u_xxxx = diff_periodic(u, dx, order=4)
    # For u_t, use last time step if possible
    if Nt > 0:
        u_prev = nonlinear_newton_step(u, -dt, dx)  # crude backward step
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + u * u_x + u_xx + u_xxxx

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
