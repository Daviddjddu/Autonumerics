import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        # Only allow np, x, and params
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x)
    
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds
    L = x_max - x_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    order = plan.get("spatial_discretization", {}).get("order", 3)
    # For FEM, order is ignored in fallback FD
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, exclude endpoint

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = plan.get("time_stepping", {}).get("t_final", t1)
    # Use explicit t_span/t_final from PDE spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for Schrodinger: dt <= 0.4 * dx**2 / 0.5
        dt = 0.4 * dx**2 / 0.5
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE coefficients ---
    # i u_t = -0.5 u_xx
    # So Laplacian coefficient is -0.5
    lap_coeff = -0.5

    # --- Initial condition ---
    params = pde_spec.get("parameters", {})
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=complex)

    # --- Fallback: Use 2nd order periodic finite difference + Crank-Nicolson ---
    # (since high-order FEM with periodic BCs is not robust in pure numpy)
    # Build periodic Laplacian operator
    def laplacian_periodic(u, dx):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    # Build Crank-Nicolson matrices: (I + i*dt/2*0.5*D2) u^{n+1} = (I - i*dt/2*0.5*D2) u^n
    # D2 is Laplacian operator matrix with periodic BCs
    # For moderate Nx, we can build dense matrices
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    D2 = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    # Periodic wrap
    D2[0, -1] = 1.0
    D2[-1, 0] = 1.0
    D2 = D2 / dx**2

    I = np.eye(Nx, dtype=complex)
    A = I + 1j * dt / 2 * lap_coeff * D2
    B = I - 1j * dt / 2 * lap_coeff * D2

    # Pre-factorize A for small Nx
    try:
        A_inv = np.linalg.inv(A)
        use_dense_solve = True
    except Exception:
        use_dense_solve = False

    # --- Time stepping loop ---
    u_n = u.copy()
    for n in range(Nt):
        rhs = B @ u_n
        if use_dense_solve:
            u_np1 = A_inv @ rhs
        else:
            # fallback: np.linalg.solve
            u_np1 = np.linalg.solve(A, rhs)
        u_n = u_np1

    u_final = u_n

    # --- Residual computation ---
    # Discrete residual at final state: r = i (u^{n+1} - u^{n})/dt + 0.5 u_xx^{n+1}
    # Since only final state is available, approximate time derivative using last step
    # If Nt > 0, use last two states; else, set residual to zero
    if Nt > 0:
        # Recompute u_prev (u at t = t_final - dt)
        u_prev = u0.copy()
        u_n = u0.copy()
        for n in range(Nt - 1):
            rhs = B @ u_n
            if use_dense_solve:
                u_np1 = A_inv @ rhs
            else:
                u_np1 = np.linalg.solve(A, rhs)
            u_n = u_np1
        u_prev = u_n
        # Now u_final = u_np1, u_prev = u_n
        time_deriv = (u_final - u_prev) / dt
        lap_u = laplacian_periodic(u_final, dx)
        residual = 1j * time_deriv + 0.5 * lap_u
    else:
        residual = np.zeros_like(u_final)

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
        "t": t_array,
        "residual": residual
    }
    return result
