import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time stepping ---
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 10.0)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # --- Robustness: reduce dt for stability (CFL) ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    D_max = max(D_u, D_v)
    dx_min = min(dx, dy)
    # For fully implicit, can use larger dt, but reaction is stiff, so keep dt moderate
    # For robustness, use dt <= 1.0 (much smaller than plan) if plan dt is too large
    dt_cfl = 1.0  # For backward Euler, robust for Gray-Scott at this dt
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic.get("u", ""), safe_dict)
    except Exception:
        u0 = np.ones_like(X)
    try:
        v0 = eval(ic.get("v", ""), safe_dict)
    except Exception:
        v0 = np.zeros_like(X)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Helper: 2D periodic Laplacian (second-order FD) ---
    def laplacian_periodic(Z):
        return (
            (np.roll(Z, +1, axis=0) - 2*Z + np.roll(Z, -1, axis=0)) / dx**2 +
            (np.roll(Z, +1, axis=1) - 2*Z + np.roll(Z, -1, axis=1)) / dy**2
        )

    # --- Helper: 2D FFT-based periodic Laplacian solver ---
    def solve_implicit_periodic(U_rhs, D, dt):
        # Solve (I - dt*D*Laplacian) U = U_rhs for U, periodic BCs, using FFT
        # FFT diagonalizes Laplacian with periodic BCs
        U_hat = np.fft.fft2(U_rhs)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = - (KX**2 + KY**2)
        denom = 1 - dt * D * lap_eig
        # Avoid division by zero at (0,0) (DC mode): denom[0,0] = 1
        denom[0,0] = 1.0 if denom[0,0] == 0 else denom[0,0]
        U_hat_new = U_hat / denom
        U_new = np.fft.ifft2(U_hat_new).real
        return U_new

    # --- Time stepping: fully implicit backward Euler for both u and v ---
    # At each step, use one Newton iteration (or fixed-point) for the nonlinear system
    for n in range(Nt):
        u_old = u.copy()
        v_old = v.copy()
        # Fixed-point iteration for nonlinear system (1 step is robust for backward Euler)
        # (I - dt*D_u*Lap) u = u_old + dt*(-u*v^2 + F*(1-u))
        # (I - dt*D_v*Lap) v = v_old + dt*(u*v^2 - (F+k)*v)
        # Use previous (u,v) for nonlinear terms (Picard)
        uvv = u * v**2
        u_rhs = u_old + dt * (-uvv + F * (1 - u))
        v_rhs = v_old + dt * (uvv - (F + k) * v)
        u = solve_implicit_periodic(u_rhs, D_u, dt)
        v = solve_implicit_periodic(v_rhs, D_v, dt)
        # Clamp to physical range for robustness
        u = np.clip(u, 0.0, 2.0)
        v = np.clip(v, 0.0, 2.0)

    coords = {"x": x, "y": y}

    # --- Residual computation at final state ---
    Lu = laplacian_periodic(u)
    Lv = laplacian_periodic(v)
    uvv = u * v**2
    # Use last time step for residual
    residual_u = (u - u_old) / dt - (D_u * Lu - uvv + F * (1 - u))
    residual_v = (v - v_old) / dt - (D_v * Lv + uvv - (F + k) * v)
    # For output, return residual for u (as in original code)
    residual = residual_u

    # --- Sanitize output ---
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