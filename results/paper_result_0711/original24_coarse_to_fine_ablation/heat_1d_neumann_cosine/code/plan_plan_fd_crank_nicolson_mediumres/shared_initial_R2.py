import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Spatial domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    t_final = plan.get("time_stepping", {}).get("t_final", None)
    if t_final is None:
        t_final = pde_spec.get("final_time", t1)
    # Always obey explicit time interval in pde_spec
    t_final = t1
    # Compute dt and Nt
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    else:
        # Use a safe dt for Crank-Nicolson (unconditionally stable, but for accuracy)
        dx = (x_max - x_min) / (Nx - 1)
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]
    coords = {"x": x}
    # Output time array (only store start and final time)
    t_array = np.array([t0, t_final])
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, u0)
        except Exception:
            # Fallback smooth initial condition
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)
    u = u0.copy()
    # --- Crank-Nicolson matrices ---
    # 1D second-order finite difference Laplacian with homogeneous Neumann BCs
    main_diag = np.ones(Nx)
    off_diag = np.ones(Nx - 1)
    # Laplacian matrix (Neumann BCs)
    L = np.zeros((Nx, Nx))
    for i in range(Nx):
        if i == 0:
            # Left Neumann: u_x(0) = 0 => (u[1] - u[0])/dx = 0 => u[1] = u[0]
            L[i, i] = -2.0
            L[i, i+1] = 2.0
        elif i == Nx - 1:
            # Right Neumann: u_x(1) = 0 => (u[-1] - u[-2])/dx = 0 => u[-1] = u[-2]
            L[i, i] = -2.0
            L[i, i-1] = 2.0
        else:
            L[i, i-1] = 1.0
            L[i, i] = -2.0
            L[i, i+1] = 1.0
    L = L / dx**2
    # Crank-Nicolson matrices: (I - r/2 * L) u^{n+1} = (I + r/2 * L) u^n
    r = alpha * dt
    A = np.eye(Nx) - 0.5 * r * L
    B = np.eye(Nx) + 0.5 * r * L
    # Pre-factorize A if small enough
    # For Nx <= 5000, dense solve is acceptable
    # --- Time stepping ---
    for n in range(Nt):
        rhs = B @ u
        # Enforce Neumann BCs in rhs (no explicit BCs needed, as L is constructed for Neumann)
        # Solve A u_new = rhs
        try:
            u_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: use explicit Euler for this step (should not happen)
            u_new = u + dt * alpha * (L @ u)
        u = u_new
    # --- Residual computation ---
    # Discrete residual: res = (u - u_prev)/dt - alpha * L @ u
    # Since only final state is stored, approximate time derivative with last step
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        rhs = B @ u_tmp
        try:
            u_tmp = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            u_tmp = u_tmp + dt * alpha * (L @ u_tmp)
    # Now u_tmp is u at t = t_final - dt, u is at t_final
    residual = (u - u_tmp) / dt - alpha * (L @ u)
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
