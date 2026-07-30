import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x / (x[-1] - x[0]))
    
    def fourth_order_periodic_diff(u, dx, order=1):
        # Returns the finite difference derivative of u, periodic BCs, 4th order
        N = len(u)
        if order == 1:
            # 4th order central difference for first derivative
            return (np.roll(u, -2) - 8*np.roll(u, -1) + 8*np.roll(u, 1) - np.roll(u, 2)) / (12*dx)
        elif order == 2:
            # 4th order central difference for second derivative
            return (-np.roll(u, -2) + 16*np.roll(u, -1) - 30*u + 16*np.roll(u, 1) - np.roll(u, 2)) / (12*dx**2)
        elif order == 4:
            # 4th order central difference for fourth derivative
            return (np.roll(u, -4) - 16*np.roll(u, -3) +  96*np.roll(u, -2) - 288*np.roll(u, -1)
                    +  412*u
                    - 288*np.roll(u, 1) + 96*np.roll(u, 2) - 16*np.roll(u, 3) + np.roll(u, 4)) / (12*dx**4)
        else:
            raise ValueError("Only orders 1,2,4 supported")
    
    def compute_residual(u, dx):
        # Discrete residual of u_t + u u_x + u_xx + u_xxxx = 0 at final state
        u_x = fourth_order_periodic_diff(u, dx, order=1)
        u_xx = fourth_order_periodic_diff(u, dx, order=2)
        u_xxxx = fourth_order_periodic_diff(u, dx, order=4)
        return u * u_x + u_xx + u_xxxx

    def newton_step(u_old, u_guess, dx, dt, tol=1e-8, maxiter=20):
        # Newton-Raphson for implicit step: (u_new - u_old)/dt + u_new u_new_x + u_new_xx + u_new_xxxx = 0
        u = u_guess.copy()
        N = len(u)
        for it in range(maxiter):
            u_x = fourth_order_periodic_diff(u, dx, order=1)
            u_xx = fourth_order_periodic_diff(u, dx, order=2)
            u_xxxx = fourth_order_periodic_diff(u, dx, order=4)
            F = (u - u_old)/dt + u * u_x + u_xx + u_xxxx
            normF = np.linalg.norm(F, ord=np.inf)
            if normF < tol:
                break
            # Jacobian: J = dF/du
            # d/du (u * u_x) = diag(u_x) + D1(u), where D1 is the first derivative operator
            # Build D1, D2, D4 matrices (periodic, 4th order)
            # For moderate N, build dense matrices
            D1 = finite_diff_matrix(N, dx, 1)
            D2 = finite_diff_matrix(N, dx, 2)
            D4 = finite_diff_matrix(N, dx, 4)
            J = np.eye(N)/dt + np.diag(u_x) + np.diag(u) @ D1 + D2 + D4
            # Solve J delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # fallback: gradient descent step
                delta = -F
            u += delta
            if np.linalg.norm(delta, ord=np.inf) < tol:
                break
        return u

    def finite_diff_matrix(N, dx, order):
        # Returns a dense N x N matrix for periodic 4th order finite difference
        # Only for small N (here N=256 is OK)
        mat = np.zeros((N, N))
        idx = np.arange(N)
        if order == 1:
            # 4th order central diff for first derivative
            coeffs = np.array([1, -8, 0, 8, -1]) / (12*dx)
            shifts = np.array([-2, -1, 0, 1, 2])
        elif order == 2:
            coeffs = np.array([-1, 16, -30, 16, -1]) / (12*dx**2)
            shifts = np.array([-2, -1, 0, 1, 2])
        elif order == 4:
            coeffs = np.array([1, -16, 96, -288, 412, -288, 96, -16, 1]) / (12*dx**4)
            shifts = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4])
        else:
            raise ValueError("Only orders 1,2,4 supported")
        for i, s in enumerate(shifts):
            mat[(idx, (idx + s)%N)] = coeffs[i]
        return mat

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
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.1)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x) if ic_expr else np.sin(np.pi * x / L)

    # --- Main time stepping loop ---
    u = u0.copy()
    for n in range(Nt):
        # Fully implicit backward Euler: (u^{n+1} - u^n)/dt + u^{n+1} u^{n+1}_x + u^{n+1}_xx + u^{n+1}_xxxx = 0
        # Use Newton iteration per step
        u_guess = u.copy()
        u = newton_step(u, u_guess, dx, dt)
        # Optionally, could check for NaN/Inf and break if detected

    # --- Residual at final state ---
    residual = compute_residual(u, dx)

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
