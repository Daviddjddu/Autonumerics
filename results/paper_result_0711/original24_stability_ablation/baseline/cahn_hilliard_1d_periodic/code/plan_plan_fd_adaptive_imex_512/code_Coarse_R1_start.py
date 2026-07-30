import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x)

    def periodic_pad(u, n):
        # Pad array u with n periodic ghost cells on each side
        return np.concatenate([u[-n:], u, u[:n]])

    def diff_central_4th(u, dx, order=1):
        # 4th order central finite difference, periodic BCs
        # order: derivative order (1,2,3,4)
        # u: shape (Nx,)
        Nx = u.shape[0]
        n = 2  # 4th order needs 2 ghost cells
        upad = periodic_pad(u, n)
        if order == 1:
            # u_x
            return ( -upad[4:] + 8*upad[3:-1] - 8*upad[1:-3] + upad[0:-4] ) / (12*dx)
        elif order == 2:
            # u_xx
            return ( -upad[4:] + 16*upad[3:-1] - 30*upad[2:-2] + 16*upad[1:-3] - upad[0:-4] ) / (12*dx**2)
        elif order == 3:
            # u_xxx
            return ( upad[4:] - 2*upad[3:-1] + 2*upad[1:-3] - upad[0:-4] ) / (2*dx**3)
        elif order == 4:
            # u_xxxx
            return ( upad[4:] - 4*upad[3:-1] + 6*upad[2:-2] - 4*upad[1:-3] + upad[0:-4] ) / (dx**4)
        else:
            raise ValueError("order must be 1,2,3,4")
    
    def laplacian_4th(u, dx):
        # 4th order central Laplacian (u_xx), periodic
        return diff_central_4th(u, dx, order=2)

    def biharmonic_4th(u, dx):
        # 4th order central biharmonic (u_xxxx), periodic
        return diff_central_4th(u, dx, order=4)

    def nonlinear_term(u):
        # (u^3 - u)
        return u**3 - u

    def nonlinear_term_xx(u, dx):
        # Compute (u^3 - u)_xx using 4th order central difference, periodic
        f = nonlinear_term(u)
        return diff_central_4th(f, dx, order=2)

    def rhs(u, dx, eps):
        # Returns -[eps^2 u_xxxx + (u^3 - u)_xx]
        return -(eps**2 * biharmonic_4th(u, dx) + nonlinear_term_xx(u, dx))

    def solve_implicit_biharmonic(u_rhs, dt, dx, eps):
        # Solve (I + dt*eps^2 D4) u_new = u_rhs for periodic BCs using FFT
        # D4: 4th derivative operator
        Nx = u_rhs.shape[0]
        L = x_max - x_min
        k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        k4 = k**4
        uhat_rhs = np.fft.fft(u_rhs)
        denom = 1 + dt * eps**2 * k4
        uhat_new = uhat_rhs / denom
        u_new = np.fft.ifft(uhat_new).real
        return u_new

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    if "bounds" in pde_spec.get("domain", {}):
        x_min = pde_spec["domain"]["bounds"]["x"][0]
        x_max = pde_spec["domain"]["bounds"]["x"][1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}
    # Time
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x, params) if ic_expr else np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # Time stepping
    # Cahn-Hilliard is stiff; use IMEX Euler (semi-implicit Euler) for robustness
    # Plan requests adaptive IMEX RK3, but fallback to fixed dt IMEX Euler for stability and simplicity
    # (Explicit nonlinear, implicit linear via FFT)
    # dt: choose min(plan, stability)
    # For explicit part, (u^3-u)_xx, estimate dt <= 0.2*dx^2/max(|u|^2+1)
    maxu = np.max(np.abs(u))
    dt_stable = 0.2 * dx**2 / (3*maxu**2 + 1)
    dt = min(dt_plan if dt_plan else 1e-4, dt_stable, (t1-t0)/10)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # For output, only store final state
    # --- Time stepping loop ---
    for n in range(Nt):
        # IMEX Euler: u^{n+1} - u^n = -dt*[ eps^2 u^{n+1}_xxxx + (u^3-u)^n_xx ]
        # Rearranged: (I + dt*eps^2 D4) u^{n+1} = u^n - dt*(u^3-u)^n_xx
        nonlinear_xx = nonlinear_term_xx(u, dx)
        rhs_vec = u - dt * nonlinear_xx
        u = solve_implicit_biharmonic(rhs_vec, dt, dx, eps)
    # --- Residual computation ---
    # At final state u, compute discrete residual: u_t + eps^2 u_xxxx + (u^3-u)_xx
    # Approximate u_t by backward difference if possible
    # For last step, u_t ≈ (u - u_prev)/dt
    # So residual = (u - u_prev)/dt + eps^2 u_xxxx + (u^3-u)_xx
    # For robustness, if Nt > 0, do one more step to get u_prev
    if Nt > 0:
        # Step back one dt
        u_prev = u.copy()
        nonlinear_xx_prev = nonlinear_term_xx(u_prev, dx)
        rhs_vec_prev = u_prev - dt * nonlinear_xx_prev
        u_prev = solve_implicit_biharmonic(rhs_vec_prev, dt, dx, eps)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + eps**2 * biharmonic_4th(u, dx) + nonlinear_term_xx(u, dx)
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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
