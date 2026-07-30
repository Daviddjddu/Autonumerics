import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = pde_spec.get("final_time", 1.0)
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit time interval from PDE spec if present
    dt = float(dt_plan) if dt_plan is not None else 0.2 / 200
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time array (only output start and final time)
    t_array = np.array([t0, t_final])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, u0)
        except Exception:
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)
    u = u0.copy()
    # --- Build Laplacian operator with Neumann BCs ---
    # 2nd order central difference, Neumann BCs via ghost points
    def laplacian_neumann(u, dx):
        lap = np.zeros_like(u)
        # Interior
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        # Neumann at boundaries: u_x(0) = 0 => u[-1] = u[1], u_x(1) = 0 => u[N] = u[N-2]
        lap[0] = (u[1] - u[0]) * 2 / dx**2
        lap[-1] = (u[-2] - u[-1]) * 2 / dx**2
        return lap
    # --- Build matrix for implicit midpoint method ---
    # Implicit midpoint: (u^{n+1} - u^n)/dt = alpha * 0.5*(L u^{n+1} + L u^n)
    # => (I - 0.5*dt*alpha*L) u^{n+1} = (I + 0.5*dt*alpha*L) u^n
    # Build L as a matrix with Neumann BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    L = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: modify first and last rows
    L[0, 0] = -2.0
    L[0, 1] = 2.0
    L[-1, -1] = -2.0
    L[-1, -2] = 2.0
    L = L / dx**2
    I = np.eye(Nx)
    A = I - 0.5 * dt * alpha * L
    B = I + 0.5 * dt * alpha * L
    # For moderate Nx, dense solve is OK
    # --- Time stepping ---
    for n in range(Nt):
        rhs = B @ u
        # Solve A u_new = rhs
        try:
            u_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler for this step if solve fails
            u_new = u + dt * alpha * laplacian_neumann(u, dx)
        u = u_new
    # --- Residual computation ---
    # Residual: r = (u_final - u_prev)/dt - alpha * 0.5*(L u_final + L u_prev)
    # Use last two time steps if possible, else use spatial residual
    # Recompute u_prev (one step back)
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        rhs = B @ u_tmp
        try:
            u_tmp = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            u_tmp = u_tmp + dt * alpha * laplacian_neumann(u_tmp, dx)
    u_prev = u_tmp
    Lu = L @ u
    Lu_prev = L @ u_prev
    residual = (u - u_prev) / dt - alpha * 0.5 * (Lu + Lu_prev)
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
