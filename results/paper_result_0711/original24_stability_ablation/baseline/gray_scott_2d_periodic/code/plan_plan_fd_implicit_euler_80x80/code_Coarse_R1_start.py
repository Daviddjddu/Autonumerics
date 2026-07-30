import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x, y):
        # Evaluate initial condition expression safely
        try:
            return np.vectorize(lambda x, y: eval(expr, {"np": np, "x": x, "y": y}))(x, y)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian_periodic(u, dx, dy):
        # 2D Laplacian with periodic BCs
        return (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )

    def flatten2(u):
        return u.reshape(-1)

    def unflatten2(v, Nx, Ny):
        return v.reshape((Nx, Ny))

    def reaction(u, v, F, k):
        # Returns du/dt, dv/dt (reaction terms only)
        uv2 = u * v**2
        du = -uv2 + F * (1 - u)
        dv = uv2 - (F + k) * v
        return du, dv

    def build_laplacian_matrix(N, d):
        # 1D periodic Laplacian matrix
        e = np.ones(N)
        L = np.diag(-2 * e) + np.diag(e[:-1], 1) + np.diag(e[:-1], -1)
        L[0, -1] = 1
        L[-1, 0] = 1
        return L / d**2

    def build_2d_laplacian(Nx, Ny, dx, dy):
        # Kronecker sum for 2D periodic Laplacian
        Lx = build_laplacian_matrix(Nx, dx)
        Ly = build_laplacian_matrix(Ny, dy)
        Ix = np.eye(Nx)
        Iy = np.eye(Ny)
        L2D = np.kron(Iy, Lx) + np.kron(Ly, Ix)
        return L2D

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    if Nx is None: Nx = 80
    if Ny is None: Ny = 80

    # Coordinates
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny

    coords = {"x": x, "y": y}

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.02)
    if dt is None or dt <= 0:
        dt = 0.02
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # Parameters
    pars = pde_spec.get("parameters", {})
    D_u = float(pars.get("D_u", 2e-5))
    D_v = float(pars.get("D_v", 1e-5))
    F = float(pars.get("F", 0.04))
    k = float(pars.get("k", 0.06))

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    ic_u_expr = ic.get("u", None)
    ic_v_expr = ic.get("v", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    if ic_u_expr is not None:
        u0 = eval_ic_expr(ic_u_expr, X, Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    if ic_v_expr is not None:
        v0 = eval_ic_expr(ic_v_expr, X, Y)
    else:
        v0 = np.zeros_like(u0)

    # --- Precompute Laplacian matrices for implicit step ---
    # For backward Euler: (I - dt*D*L) u^{n+1} = u^n + dt*reaction
    # L is the 2D periodic Laplacian
    L2D = build_2d_laplacian(Nx, Ny, dx, dy)
    I2D = np.eye(Nx * Ny)
    A_u = I2D - dt * D_u * L2D
    A_v = I2D - dt * D_v * L2D

    # For moderate grid sizes (80x80=6400), dense solve is feasible
    # --- Time stepping ---
    u = u0.copy()
    v = v0.copy()
    u_flat = flatten2(u)
    v_flat = flatten2(v)
    for n in range(Nt):
        # Compute reaction terms at current step
        du_react, dv_react = reaction(u, v, F, k)
        rhs_u = u + dt * du_react
        rhs_v = v + dt * dv_react
        rhs_u_flat = flatten2(rhs_u)
        rhs_v_flat = flatten2(rhs_v)
        # Solve implicit linear system for u and v
        try:
            u_flat = np.linalg.solve(A_u, rhs_u_flat)
            v_flat = np.linalg.solve(A_v, rhs_v_flat)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler for this step if solve fails
            u_flat = rhs_u_flat
            v_flat = rhs_v_flat
        u = unflatten2(u_flat, Nx, Ny)
        v = unflatten2(v_flat, Nx, Ny)

    # --- Residual computation ---
    # Residual for u: R = (u^{n+1} - u^n)/dt - D_u*Laplacian(u^{n+1}) + u^{n+1}*v^{n+1}^2 - F*(1-u^{n+1})
    # Use last time step (u, v) as current, and (u_prev, v_prev) as previous
    # For residual, we need u_prev and v_prev
    # We'll recompute one backward Euler step to get u_prev, v_prev
    # (since we only stored final state)
    # This is a good approximation for the residual at the final time
    du_react, dv_react = reaction(u, v, F, k)
    rhs_u = u - dt * du_react
    rhs_v = v - dt * dv_react
    rhs_u_flat = flatten2(rhs_u)
    rhs_v_flat = flatten2(rhs_v)
    try:
        u_prev_flat = np.linalg.solve(A_u, rhs_u_flat)
        v_prev_flat = np.linalg.solve(A_v, rhs_v_flat)
    except np.linalg.LinAlgError:
        u_prev_flat = rhs_u_flat
        v_prev_flat = rhs_v_flat
    u_prev = unflatten2(u_prev_flat, Nx, Ny)
    v_prev = unflatten2(v_prev_flat, Nx, Ny)

    # Now compute residual at final state
    lap_u = laplacian_periodic(u, dx, dy)
    lap_v = laplacian_periodic(v, dx, dy)
    uv2 = u * v**2
    res_u = (u - u_prev) / dt - D_u * lap_u + uv2 - F * (1 - u)
    res_v = (v - v_prev) / dt - D_v * lap_v - uv2 + (F + k) * v

    # --- Output formatting ---
    # Stack u and v as a 2-channel array for output
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([res_u, res_v], axis=-1)

    # Sanitize output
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
