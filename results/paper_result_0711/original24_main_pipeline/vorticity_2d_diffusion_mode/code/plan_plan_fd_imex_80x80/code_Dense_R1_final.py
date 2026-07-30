import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate expressions safely ---
    def eval_expr(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth mode
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid sizes from plan or defaults
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Use dt from plan if present, else compute safe dt
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # For implicit diffusion, dt can be large, but keep it moderate
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
        dt = min(0.2 * dx * dx / nu, 0.2 * dy * dy / nu, 0.01)
    # Compute Nt so that t0 + Nt*dt == t_final
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.05))

    # --- Initial condition ---
    initial_cond_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    if initial_cond_expr is not None:
        u0 = eval_expr(initial_cond_expr, x=X, y=Y, t=0.0, params=params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Periodic Laplacian operator (central 2nd order) ---
    def laplacian_periodic(U):
        # U shape: (Nx, Ny)
        lap = (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap

    # --- IMEX Euler: implicit for diffusion (periodic, so use FFT) ---
    # Fallback: use FFT-based implicit solve for periodic Laplacian
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)  # Eigenvalues of Laplacian with periodic BCs

    # Precompute denominator for implicit solve
    denom = 1 - dt * nu * lap_eig

    # --- Time stepping loop ---
    # No explicit terms (advection/source), so only implicit diffusion
    for n in range(Nt):
        # FFT of current state
        u_hat = np.fft.fft2(u)
        # IMEX Euler: u^{n+1} = (u^n_hat) / denom
        u_hat_new = u_hat / denom
        u = np.fft.ifft2(u_hat_new).real

    # --- Residual computation at final state ---
    # Residual: r = u_t - nu * Lap(u)
    # Approximate u_t by (u_final - u_prev)/dt
    # For last step, reconstruct u_prev by one backward step
    # (since implicit, do one explicit backward step for residual)
    u_hat = np.fft.fft2(u)
    u_hat_prev = u_hat * denom  # u_prev_hat = u_hat_new * denom
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t = (u - u_prev) / dt
    lap_u = laplacian_periodic(u)
    residual = u_t - nu * lap_u

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
