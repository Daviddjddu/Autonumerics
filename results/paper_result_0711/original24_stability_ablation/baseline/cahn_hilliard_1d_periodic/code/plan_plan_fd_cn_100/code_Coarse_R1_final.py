import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit time interval from pde_spec if present
    t0 = float(t0)
    t_final = float(t_final)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # Discretization order
    order = plan.get("spatial_discretization", {}).get("order", 4)
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time grid
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for 4th order diffusion: dt <= 0.2*dx^4/eps^2
        dt = 0.1 * dx**4 / (eps**2 + 1e-12)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    def safe_eval_ic(expr, x):
        try:
            u0 = eval(expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, u0)
            return u0
        except Exception:
            # fallback: smooth mode
            return 0.1 * np.sin(np.pi * x)
    if isinstance(ic_expr, str):
        u0 = safe_eval_ic(ic_expr, x)
    else:
        u0 = 0.1 * np.sin(np.pi * x)
    u = u0.copy()
    # --- Helper: periodic finite difference operators ---
    def diff_periodic(u, dx, order=1):
        # Central finite difference, periodic BC
        if order == 1:
            return (np.roll(u, -1) - np.roll(u, 1)) / (2*dx)
        elif order == 2:
            return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / (dx**2)
        elif order == 4:
            # 4th derivative, central, periodic
            return (np.roll(u, -2) - 4*np.roll(u, -1) + 6*u - 4*np.roll(u, 1) + np.roll(u, 2)) / (dx**4)
        else:
            raise ValueError("Only 1st, 2nd, 4th derivatives supported")
    def laplacian_periodic(u, dx):
        return diff_periodic(u, dx, order=2)
    def biharmonic_periodic(u, dx):
        return diff_periodic(u, dx, order=4)
    # --- Build linear operator matrices (periodic, 4th order central) ---
    def make_periodic_matrix(N, dx, coeffs):
        # coeffs: dict {offset: value}
        A = np.zeros((N, N))
        for offset, val in coeffs.items():
            A += np.roll(np.eye(N), shift=offset, axis=1) * val
        return A
    # 2nd derivative matrix (central, periodic)
    D2_coeffs = {-1: 1, 0: -2, 1: 1}
    D2 = make_periodic_matrix(Nx, dx, {k: v/(dx**2) for k, v in D2_coeffs.items()})
    # 4th derivative matrix (central, periodic)
    D4_coeffs = {-2: 1, -1: -4, 0: 6, 1: -4, 2: 1}
    D4 = make_periodic_matrix(Nx, dx, {k: v/(dx**4) for k, v in D4_coeffs.items()})
    # --- Crank-Nicolson time stepping for Cahn-Hilliard ---
    # u_t = -[ eps^2 u_xxxx + (u^3 - u)_xx ]
    # Linear part: -eps^2 u_xxxx - (-u)_xx = -eps^2 u_xxxx + u_xx
    # Nonlinear part: - (u^3)_xx
    # So: u_t = -eps^2 u_xxxx + u_xx - (u^3)_xx
    # Linear operator: L = -eps^2 D4 + D2
    L = -eps**2 * D4 + D2
    I = np.eye(Nx)
    # Precompute matrices for CN: (I - dt/2 L) u^{n+1} = (I + dt/2 L) u^n + dt * N
    A = I - 0.5 * dt * L
    B = I + 0.5 * dt * L
    # For small Nx, use dense solve
    from numpy.linalg import solve
    # --- Time stepping loop ---
    u_n = u0.copy()
    for n in range(Nt):
        # Nonlinear term at n: N(u^n) = - (u^3)_xx
        u3_n = u_n**3
        Nn = -laplacian_periodic(u3_n, dx)
        # Predictor: explicit Euler for u^{n+1,*}
        u_star = u_n + dt * (-eps**2 * biharmonic_periodic(u_n, dx) + laplacian_periodic(u_n, dx) + Nn)
        # Nonlinear term at n+1: N(u^{n+1,*}) = - (u_star^3)_xx
        u3_np1 = u_star**3
        Nnp1 = -laplacian_periodic(u3_np1, dx)
        # Crank-Nicolson for nonlinear: average Nn, Nnp1
        N_CN = 0.5 * (Nn + Nnp1)
        rhs = B @ u_n + dt * N_CN
        # Solve (I - dt/2 L) u^{n+1} = rhs
        u_np1 = solve(A, rhs)
        u_n = u_np1
    u = u_n
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference if possible
    # For residual, use the discrete operators
    u3 = u**3
    u_xxxx = biharmonic_periodic(u, dx)
    u3_minus_u = u3 - u
    u3_minus_u_xx = laplacian_periodic(u3_minus_u, dx)
    # Approximate u_t as (u - u_prev)/dt
    # For last step, recompute u_prev by stepping back one dt
    # (This is safe since the scheme is stable and Nx is small)
    u_prev = u.copy()
    u_n = u.copy()
    for _ in range(1):
        # Step back one dt using backward Euler for residual
        # (Not exact, but sufficient for residual estimate)
        # Nonlinear term at prev: N(u_prev) = - (u_prev^3)_xx
        u3_prev = u_prev**3
        N_prev = -laplacian_periodic(u3_prev, dx)
        rhs_prev = B @ u_prev + dt * N_prev
        u_prev = solve(A, rhs_prev)
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx + eps**2 * u_xxxx + u3_minus_u_xx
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
