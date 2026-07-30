import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time stepping ---
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    dt = plan.get("time_stepping", {}).get("dt", 1.0)
    if dt is None or dt <= 0:
        dt = 1.0
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic = pde_spec.get("initial_condition", {})
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic.get("u", ""), {}, safe_dict)
    except Exception:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    try:
        v0 = eval(ic.get("v", ""), {}, safe_dict)
    except Exception:
        v0 = np.zeros_like(X)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Crank-Nicolson for diffusion, explicit for reaction (IMEX) ---
    # For coupled nonlinear system, use IMEX: CN for diffusion, explicit for reaction.
    # For each step: u^{n+1} - u^n = dt/2 * [D (Lap u^{n+1} + Lap u^n)] + dt * R(u^n, v^n)
    # This requires solving (I - (dt/2) D Lap) u^{n+1} = rhs
    # We'll use FFT for periodic Laplacian inversion for efficiency and robustness.

    # --- Precompute FFT Laplacian eigenvalues for periodic BCs ---
    kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = - (KX**2 + KY**2)
    I = 1.0

    # --- Main time stepping loop ---
    u_curr = u.copy()
    v_curr = v.copy()
    for n in range(Nt):
        # Reaction terms at n
        uvv = u_curr * v_curr**2
        Ru = -uvv + F*(1-u_curr)
        Rv =  uvv - (F+k)*v_curr

        # Compute right-hand sides for IMEX CN
        # u_rhs = u^n + dt/2 * D_u * Lap u^n + dt * Ru
        # v_rhs = v^n + dt/2 * D_v * Lap v^n + dt * Rv
        lap_u = laplacian(u_curr)
        lap_v = laplacian(v_curr)
        u_rhs = u_curr + 0.5*dt*D_u*lap_u + dt*Ru
        v_rhs = v_curr + 0.5*dt*D_v*lap_v + dt*Rv

        # Solve (I - dt/2 D Lap) u^{n+1} = u_rhs in Fourier space
        # For each field:
        def solve_cn(rhs, D):
            rhs_hat = np.fft.fft2(rhs)
            denom = I - 0.5*dt*D*lap_eig
            # Avoid division by zero at k=0 (should be fine for periodic Laplacian)
            sol_hat = rhs_hat / denom
            sol = np.fft.ifft2(sol_hat).real
            return sol

        u_next = solve_cn(u_rhs, D_u)
        v_next = solve_cn(v_rhs, D_v)

        # Enforce physical bounds (Gray-Scott is bounded in [0,1])
        u_next = np.clip(u_next, 0.0, 1.0)
        v_next = np.clip(v_next, 0.0, 1.0)

        u_curr, v_curr = u_next, v_next

    # --- Output: only final state ---
    u = u_curr
    v = v_curr

    # --- Residual computation ---
    # Compute residual for u and v at final state
    # Discrete residual: r = (u^{n+1} - u^n)/dt - D Lap u^{n+1} + u*v^2 - F*(1-u)
    # Use last time step difference for time derivative
    # For residual, we need u_prev, v_prev (from previous step)
    # We'll recompute one backward Euler step for residual
    # If Nt > 1, do one backward step; else use zeros
    if Nt > 0:
        # Rewind one step to get u_prev, v_prev
        # (This is a little inefficient, but robust for residual)
        u_prev = u0.copy()
        v_prev = v0.copy()
        u_tmp = u0.copy()
        v_tmp = v0.copy()
        for n in range(Nt-1):
            uvv = u_tmp * v_tmp**2
            Ru = -uvv + F*(1-u_tmp)
            Rv =  uvv - (F+k)*v_tmp
            lap_u = laplacian(u_tmp)
            lap_v = laplacian(v_tmp)
            u_rhs = u_tmp + 0.5*dt*D_u*lap_u + dt*Ru
            v_rhs = v_tmp + 0.5*dt*D_v*lap_v + dt*Rv
            u_tmp = solve_cn(u_rhs, D_u)
            v_tmp = solve_cn(v_rhs, D_v)
            u_tmp = np.clip(u_tmp, 0.0, 1.0)
            v_tmp = np.clip(v_tmp, 0.0, 1.0)
        u_prev = u_tmp
        v_prev = v_tmp
        # Time derivative
        du_dt = (u - u_prev) / dt
        dv_dt = (v - v_prev) / dt
    else:
        du_dt = np.zeros_like(u)
        dv_dt = np.zeros_like(v)

    lap_u = laplacian(u)
    lap_v = laplacian(v)
    uvv = u * v**2
    Ru = -uvv + F*(1-u)
    Rv =  uvv - (F+k)*v
    residual_u = du_dt - D_u*lap_u - Ru
    residual_v = dv_dt - D_v*lap_v - Rv

    # For output, stack u and v along a new axis: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)

    # --- Output dictionary ---
    coords = {"x": x, "y": y}
    t_out = np.array([t1])
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
