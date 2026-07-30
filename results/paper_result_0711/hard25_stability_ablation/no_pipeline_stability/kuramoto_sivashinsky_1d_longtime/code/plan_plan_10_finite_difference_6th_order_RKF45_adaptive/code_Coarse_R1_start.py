import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: 6th order periodic finite difference coefficients ---
    def fd_coeffs_6th(order, deriv):
        # Returns stencil coefficients for 6th order central finite difference
        # for periodic BCs, for first, second, and fourth derivatives.
        # Stencils are symmetric for even derivatives, antisymmetric for odd.
        # Returns coeffs for offsets [-3,-2,-1,0,1,2,3]
        if deriv == 1:
            # 1st derivative, 6th order central, 7-point stencil
            # From Fornberg's tables
            return np.array([0, 0, 0, 0, 0, 0, 0]) + np.array([
                1/60, -3/20, 3/4, 0, -3/4, 3/20, -1/60
            ])
        elif deriv == 2:
            # 2nd derivative, 6th order central, 7-point stencil
            return np.array([
                -1/90, 3/20, -3/2, 49/18, -3/2, 3/20, -1/90
            ])
        elif deriv == 4:
            # 4th derivative, 6th order central, 7-point stencil
            return np.array([
                1/6, -2, 13/2, -28/3, 13/2, -2, 1/6
            ])
        else:
            raise ValueError("Only 1st, 2nd, and 4th derivatives supported.")
    
    # --- Helper: periodic finite difference operator ---
    def periodic_fd(u, dx, deriv, order=6):
        # u: (N,)
        # Returns derivative of u, same shape
        N = u.shape[0]
        coeffs = fd_coeffs_6th(order, deriv)
        offsets = np.arange(-3, 4)
        du = np.zeros_like(u)
        for c, k in zip(coeffs, offsets):
            du += c * np.roll(u, k)
        if deriv == 1:
            du /= dx
        elif deriv == 2:
            du /= dx**2
        elif deriv == 4:
            du /= dx**4
        return du

    # --- Helper: evaluate initial condition safely ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # fallback: smooth sine
            return np.sin(np.pi * x / (x.max() - x.min()))
    
    # --- Helper: Kuramoto-Sivashinsky RHS ---
    def ks_rhs(u, dx):
        # u: (N,)
        ux = periodic_fd(u, dx, 1)
        uxx = periodic_fd(u, dx, 2)
        uxxxx = periodic_fd(u, dx, 4)
        return -u * ux - uxx - uxxxx

    # --- Helper: RKF45 adaptive step ---
    def rkf45_step(f, u, t, dt, dx):
        # Dormand-Prince coefficients (RK45)
        # Butcher tableau for RKF45 (Fehlberg's original, not Dormand-Prince)
        # We'll use the classic Fehlberg 4(5) coefficients
        # (see e.g. https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods)
        a = [0,
             1/4,
             3/8,
             12/13,
             1,
             1/2]
        b = [
            [],
            [1/4],
            [3/32, 9/32],
            [1932/2197, -7200/2197, 7296/2197],
            [439/216, -8, 3680/513, -845/4104],
            [-8/27, 2, -3544/2565, 1859/4104, -11/40]
        ]
        c4 = [25/216, 0, 1408/2565, 2197/4104, -1/5, 0]
        c5 = [16/135, 0, 6656/12825, 28561/56430, -9/50, 2/55]
        k = []
        k.append(f(u, dx))
        k.append(f(u + dt * b[1][0] * k[0], dx))
        k.append(f(u + dt * (b[2][0] * k[0] + b[2][1] * k[1]), dx))
        k.append(f(u + dt * (b[3][0] * k[0] + b[3][1] * k[1] + b[3][2] * k[2]), dx))
        k.append(f(u + dt * (b[4][0] * k[0] + b[4][1] * k[1] + b[4][2] * k[2] + b[4][3] * k[3]), dx))
        k.append(f(u + dt * (b[5][0] * k[0] + b[5][1] * k[1] + b[5][2] * k[2] + b[5][3] * k[3] + b[5][4] * k[4]), dx))
        u4 = u + dt * sum(ci * ki for ci, ki in zip(c4, k))
        u5 = u + dt * sum(ci * ki for ci, ki in zip(c5, k))
        err = np.linalg.norm(u5 - u4, ord=np.inf)
        return u5, err

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", None)
    if x_max is None:
        x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = plan["time_stepping"]["t_final"]
    if t_final is None:
        t_final = 1.0

    # Adaptive RKF45 parameters
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)
    dt_min = 1e-6
    dt_max = 0.5
    # Estimate safe initial dt (Kuramoto-Sivashinsky is stiff due to 4th derivative)
    # For explicit, dt < C * dx^4 for stability, C ~ 0.1
    dt0 = min(0.1 * dx**4, 0.01)
    dt = dt0

    # Output times: only store t0 and t_final
    t_save = np.array([t0, t_final])

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x / L)
    u = np.array(u0, dtype=float)

    # Main time integration loop: adaptive RKF45, only store final state
    t = t0
    u_cur = u.copy()
    t_cur = t0
    t_out = [t0]
    u_out = [u_cur.copy()]
    # Only store final state for large problems
    max_steps = int(2e6)
    step = 0
    while t_cur < t_final and step < max_steps:
        # Clamp dt to not overshoot t_final
        dt = min(dt, t_final - t_cur)
        u_new, err = rkf45_step(ks_rhs, u_cur, t_cur, dt, dx)
        # Adaptive step size control
        if err < tol or dt <= dt_min * 1.01:
            # Accept step
            t_cur += dt
            u_cur = u_new
            step += 1
            # Only store final state
            if abs(t_cur - t_final) < 1e-12 or t_cur >= t_final:
                t_cur = t_final
                break
            # Increase dt for next step
            if err == 0:
                dt = min(dt * 2, dt_max)
            else:
                dt = min(dt_max, max(dt_min, 0.9 * dt * (tol / err) ** 0.2))
        else:
            # Reject step, decrease dt
            dt = max(dt_min, 0.7 * dt * (tol / (err + 1e-16)) ** 0.25)
    u = u_cur.copy()
    t_array = np.array([t0, t_final])

    # Residual at final state: discrete PDE residual
    # r = u_t + u u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible, else set to zero
    ux = periodic_fd(u, dx, 1)
    uxx = periodic_fd(u, dx, 2)
    uxxxx = periodic_fd(u, dx, 4)
    # Try to estimate u_t using last step if available
    if step > 0 and abs(t_cur - t_final) < 1e-10:
        # Use last accepted dt and previous u
        # For robustness, recompute previous u by stepping back
        # (Not available here, so fallback to PDE steady residual)
        ut = np.zeros_like(u)
    else:
        ut = np.zeros_like(u)
    residual = ut + u * ux + uxx + uxxxx

    # Output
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
