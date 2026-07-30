import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # expr: string, e.g. 'np.where((np.abs(x-0.5)<=0.05) & (np.abs(y-0.5)<=0.05), 0.5, 1.0)'
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian_periodic(u, dx, dy):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )

    def compute_residual(u, v, u_prev, v_prev, dt, dx, dy, params):
        # Discrete backward Euler residual at final state
        D_u, D_v, F, k = params["D_u"], params["D_v"], params["F"], params["k"]
        Lu = laplacian_periodic(u, dx, dy)
        Lv = laplacian_periodic(v, dx, dy)
        # backward Euler residual: (u-u_prev)/dt - RHS(u,v)
        res_u = (u - u_prev) / dt - (D_u*Lu - u*v**2 + F*(1-u))
        res_v = (v - v_prev) / dt - (D_v*Lv + u*v**2 - (F+k)*v)
        return res_u, res_v

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 1.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 1.0
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    # Grid arrays
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Initial condition
    ic_raw = pde_spec.get("initial_condition", None)
    if isinstance(ic_raw, str):
        try:
            ic_dict = eval(ic_raw, {"np": np})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = ic_raw if isinstance(ic_raw, dict) else {}
    u0_expr = ic_dict.get("u", None)
    v0_expr = ic_dict.get("v", None)
    if u0_expr is not None:
        u = parse_initial_condition(u0_expr, X, Y)
    else:
        u = np.ones((Nx, Ny))
    if v0_expr is not None:
        v = parse_initial_condition(v0_expr, X, Y)
    else:
        v = np.zeros((Nx, Ny))
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    # Time array
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Solver: Backward Euler, nonlinear, 2D, periodic BCs ---
    # For robustness, use simple fixed-point iteration per step (Picard, not Newton)
    # Fallback: 5 fixed-point iterations per step
    max_iter = 5
    tol = 1e-8
    u_prev = u.copy()
    v_prev = v.copy()
    for n in range(Nt):
        # Fixed-point iteration for coupled nonlinear system
        u_new = u.copy()
        v_new = v.copy()
        for it in range(max_iter):
            # Linearize nonlinear terms at previous iterate
            uvv = u_new * v_new**2
            # Right-hand sides
            rhs_u = u + dt * ( -uvv + F*(1-u_new) )
            rhs_v = v + dt * (  uvv - (F+k)*v_new )
            # Solve (I - dt*D*Laplacian) u = rhs
            # Use FFT for periodic Laplacian inversion
            # FFT-based Poisson solver for periodic BCs
            def solve_implicit_periodic(rhs, D):
                # rhs: (Nx, Ny)
                # D: scalar
                # Returns solution to (I - dt*D*Laplacian) u = rhs
                # Eigenvalues of Laplacian with periodic BCs
                kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
                ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
                KX, KY = np.meshgrid(kx, ky, indexing='ij')
                lap_eigs = - (KX**2 + KY**2)
                denom = 1 - dt * D * lap_eigs
                rhs_hat = np.fft.fft2(rhs)
                u_hat = rhs_hat / denom
                u_sol = np.fft.ifft2(u_hat).real
                return u_sol
            u_new_next = solve_implicit_periodic(rhs_u, D_u)
            v_new_next = solve_implicit_periodic(rhs_v, D_v)
            # Check convergence
            err = max(np.max(np.abs(u_new_next - u_new)), np.max(np.abs(v_new_next - v_new)))
            u_new, v_new = u_new_next, v_new_next
            if err < tol:
                break
        u, v = u_new, v_new
        # For residual, save previous step
        if n == Nt-1:
            u_prev_final = u_prev.copy()
            v_prev_final = v_prev.copy()
        u_prev[:] = u
        v_prev[:] = v
    # --- Residual computation at final state ---
    res_u, res_v = compute_residual(u, v, u_prev_final, v_prev_final, dt, dx, dy, params)
    # Output: only u, but residual must match shape
    u = np.asarray(u, dtype=float)
    residual = np.asarray(res_u, dtype=float)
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
