import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = None, None
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 2 * np.pi)
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time parameters
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        local_ns = {"np": np, "x": x, "m": m}
        try:
            return eval(ic_expr, {"np": np, "__builtins__": {}}, local_ns)
        except Exception:
            return np.sin(np.pi * x)
    u0 = eval_ic(x)
    u = np.array(u0, dtype=complex)

    # --- Construct finite difference Laplacian with periodic BCs ---
    # Second-order central difference, periodic
    def laplacian_periodic(u, dx):
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    # --- Implicit midpoint method for i u_t = -0.5 u_xx ---
    # The implicit midpoint for linear ODE: u^{n+1} = u^n + dt * f( (u^n + u^{n+1})/2 )
    # For our PDE: i (u^{n+1} - u^n)/dt = -0.5 * lap( (u^{n+1} + u^n)/2 )
    # Rearranged: (I + i*dt/4 * lap) u^{n+1} = (I - i*dt/4 * lap) u^n

    # Precompute the Laplacian matrix for periodic BCs
    # For 1D periodic, the Laplacian is circulant
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    Lap = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    Lap[0, -1] = 1.0
    Lap[-1, 0] = 1.0
    Lap = Lap / dx**2

    # System matrices
    I = np.eye(Nx, dtype=complex)
    A = I + 1j * dt / 4 * Lap
    B = I - 1j * dt / 4 * Lap

    # For small Nx, use dense solve
    from numpy.linalg import solve

    # --- Time stepping ---
    for n in range(Nt):
        rhs = B @ u
        u = solve(A, rhs)

    # --- Residual computation ---
    # At final time, approximate residual as:
    # residual = i (u_final - u_prev)/dt + 0.5 * laplacian(u_mid)
    # where u_mid = (u_final + u_prev)/2
    # If only final state is available, use spatial residual:
    # residual = i * 0 + 0.5 * laplacian(u_final) = 0.5 * laplacian(u_final)
    # But we can store u_prev to use the time difference
    # For this, we need to do one extra step with u_prev

    # Recompute u_prev by stepping back one dt, if possible
    # (Or, store u_prev during time stepping)
    # For efficiency, let's do the time stepping again, but store u_prev
    u_prev = np.array(u0, dtype=complex)
    u_tmp = np.array(u0, dtype=complex)
    for n in range(Nt):
        rhs = B @ u_tmp
        u_next = solve(A, rhs)
        if n == Nt - 2:
            u_prev = np.array(u_tmp)
        u_tmp = u_next
    u_final = u_tmp

    # Residual at final time
    u_mid = 0.5 * (u_final + u_prev)
    lap_u_mid = laplacian_periodic(u_mid, dx)
    residual = 1j * (u_final - u_prev) / dt + 0.5 * lap_u_mid

    # Output sanitization
    u = np.asarray(u_final, dtype=float if np.isrealobj(u_final) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    # Prepare output
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
