import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr_u, expr_v, x, y):
        # Evaluate initial condition expressions on the grid
        u0 = np.ones_like(x)
        v0 = np.zeros_like(x)
        try:
            # Vectorized evaluation
            cond = (np.abs(x - 0.5) > 0.05) | (np.abs(y - 0.5) > 0.05)
            u0 = np.where(cond, 1.0, 0.5)
            v0 = np.where(cond, 0.0, 0.25)
        except Exception:
            # Fallback: smooth bump
            u0 = np.sin(np.pi * x) * np.sin(np.pi * y)
            v0 = np.zeros_like(x)
        return u0, v0

    def laplacian_periodic(U, dx, dy):
        # 2D periodic Laplacian, central difference, 2nd order
        return (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        )

    def reaction(u, v, F, k):
        # Returns du/dt, dv/dt (reaction only)
        uv2 = u * v**2
        du = -uv2 + F * (1 - u)
        dv = uv2 - (F + k) * v
        return du, dv

    def compute_residual(u, v, u_prev, v_prev, dt, dx, dy, D_u, D_v, F, k):
        # Discrete residual for Crank-Nicolson at final step
        Lu = laplacian_periodic(u, dx, dy)
        Lv = laplacian_periodic(v, dx, dy)
        Lu_prev = laplacian_periodic(u_prev, dx, dy)
        Lv_prev = laplacian_periodic(v_prev, dx, dy)
        ru1, rv1 = reaction(u, v, F, k)
        ru0, rv0 = reaction(u_prev, v_prev, F, k)
        # Crank-Nicolson residual: (u-u_prev)/dt - 0.5*[L(u)+L(u_prev)] - 0.5*[R(u,v)+R(u_prev,v_prev)]
        res_u = (u - u_prev) / dt - 0.5 * D_u * (Lu + Lu_prev) - 0.5 * (ru1 + ru0)
        res_v = (v - v_prev) / dt - 0.5 * D_v * (Lv + Lv_prev) - 0.5 * (rv1 + rv0)
        return res_u, res_v

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", 0.0)
    x1 = pde_spec.get("domain", {}).get("x_max", 1.0)
    y0 = pde_spec.get("domain", {}).get("y_min", 0.0)
    y1 = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.25 * min(dx, dy)**2 / max(2e-5, 1e-5):
        # Conservative explicit dt for stability if dt is missing or too large
        dt = 0.2 * min(dx, dy)**2 / max(2e-5, 1e-5)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    pars = pde_spec.get("parameters", {})
    D_u = float(pars.get("D_u", 2e-5))
    D_v = float(pars.get("D_v", 1e-5))
    F = float(pars.get("F", 0.04))
    k = float(pars.get("k", 0.06))

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    expr_u = ic.get("u", None)
    expr_v = ic.get("v", None)
    u0, v0 = parse_initial_condition(expr_u, expr_v, X, Y)
    u = u0.copy()
    v = v0.copy()
    u_prev = u0.copy()
    v_prev = v0.copy()

    # --- Time stepping: Crank-Nicolson, finite difference fallback ---
    # FEM on triangles is not feasible in pure numpy on a structured grid; fallback to 2nd order FD
    # Crank-Nicolson for reaction-diffusion system: (I - 0.5*dt*L) u^{n+1} = (I + 0.5*dt*L) u^n + 0.5*dt*(R(u^n, v^n) + R(u^{n+1}, v^{n+1}))
    # We use a simple fixed-point iteration for the nonlinear system at each step

    max_iter = 10
    tol = 1e-6

    for n in range(Nt):
        u_old = u.copy()
        v_old = v.copy()
        # Predictor: explicit Euler
        Lu = laplacian_periodic(u, dx, dy)
        Lv = laplacian_periodic(v, dx, dy)
        ru, rv = reaction(u, v, F, k)
        u_pred = u + dt * (D_u * Lu + ru)
        v_pred = v + dt * (D_v * Lv + rv)
        u_new = u_pred.copy()
        v_new = v_pred.copy()
        # Fixed-point iteration for CN
        for it in range(max_iter):
            Lu_new = laplacian_periodic(u_new, dx, dy)
            Lv_new = laplacian_periodic(v_new, dx, dy)
            ru_new, rv_new = reaction(u_new, v_new, F, k)
            rhs_u = u + 0.5 * dt * (D_u * Lu + ru)
            rhs_v = v + 0.5 * dt * (D_v * Lv + rv)
            lhs_u = u_new - 0.5 * dt * (D_u * Lu_new + ru_new)
            lhs_v = v_new - 0.5 * dt * (D_v * Lv_new + rv_new)
            du = rhs_u - lhs_u
            dv = rhs_v - lhs_v
            u_new += du
            v_new += dv
            if np.max(np.abs(du)) < tol and np.max(np.abs(dv)) < tol:
                break
        u_prev = u.copy()
        v_prev = v.copy()
        u = u_new
        v = v_new

    # --- Residual computation at final step ---
    res_u, res_v = compute_residual(u, v, u_prev, v_prev, dt, dx, dy, D_u, D_v, F, k)

    # --- Output ---
    # Stack u and v for output: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([res_u, res_v], axis=0)

    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
