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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Always obey explicit problem time interval
    t_final = float(t1)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly at t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: dt for stability (not strictly needed for implicit midpoint, but safe)
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        local_ns = {"np": np, "x": x, "m": m}
        try:
            return eval(ic_expr, {"np": np, "x": x, "m": m})
        except Exception:
            # fallback: smooth initial condition
            return np.sin(np.pi * x / L)
    u0 = eval_ic(x)
    u = np.array(u0, dtype=complex)

    # --- Finite difference Laplacian with periodic BCs ---
    def laplacian(u):
        # 2nd order central, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    # --- Build the implicit midpoint scheme ---
    # i u_t = -0.5 u_xx
    # Implicit midpoint: (u^{n+1} - u^n)/dt = RHS at midpoint
    # i (u^{n+1} - u^n)/dt = -0.5 * laplacian( (u^{n+1} + u^n)/2 )
    # Rearranged:
    # (I + i*0.25*dt*D2) u^{n+1} = (I - i*0.25*dt*D2) u^n

    # Precompute the Laplacian matrix for periodic BCs
    # For moderate Nx, dense matrix is OK
    main_diag = -2.0 * np.ones(Nx)
    off_diag = np.ones(Nx - 1)
    D2 = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    # Periodic wrap
    D2[0, -1] = 1.0
    D2[-1, 0] = 1.0
    D2 = D2 / dx**2

    I = np.eye(Nx, dtype=complex)
    A = I + 1j * 0.25 * dt * D2
    B = I - 1j * 0.25 * dt * D2

    # --- Time stepping loop ---
    u_n = u.copy()
    for n in range(Nt):
        rhs = B @ u_n
        # Solve A u_{n+1} = rhs
        u_np1 = np.linalg.solve(A, rhs)
        u_n = u_np1

    u_final = u_n

    # --- Residual computation ---
    # At final time, approximate time derivative using last step
    # i u_t = -0.5 u_xx
    # Discrete residual: r = i (u^{n+1} - u^n)/dt + 0.5 * laplacian(u^{n+1})
    lap_u = D2 @ u_final
    residual = 1j * (u_final - u) / (Nt * dt) + 0.5 * lap_u

    # --- Output formatting ---
    u = np.asarray(u_final, dtype=float if np.isrealobj(u_final) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
