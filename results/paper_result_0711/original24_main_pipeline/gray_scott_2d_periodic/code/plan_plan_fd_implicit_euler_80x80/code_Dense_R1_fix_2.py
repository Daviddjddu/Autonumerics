import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    if Nx is None: Nx = 80
    if Ny is None: Ny = 80

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    Nt_plan = plan_time.get("Nt", None)

    # Compute a robust dt for stability (even though backward Euler is unconditionally stable for linear problems,
    # the nonlinear fixed-point iteration can diverge for large dt)
    # Use a smaller dt than plan if needed
    max_dt_diff = 0.5 * min(dx, dy)**2 / max(D_u, D_v)
    # For Gray-Scott, dt ~ 0.001 is robust for 80x80 grid and nonlinear fixed-point
    safe_dt = min(0.001, max_dt_diff)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > safe_dt:
            dt = safe_dt
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > safe_dt:
            Nt = int(np.ceil((t_final - t0) / safe_dt))
            dt = (t_final - t0) / Nt
    else:
        dt = safe_dt
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.ones((Nx, Ny))
    v0 = np.zeros((Nx, Ny))
    patch = (np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)
    u0[patch] = 0.5
    v0[patch] = 0.25

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, +1, axis=0) - 2*f + np.roll(f, -1, axis=0)) / dx**2 +
            (np.roll(f, +1, axis=1) - 2*f + np.roll(f, -1, axis=1)) / dy**2
        )

    # --- Time stepping: Implicit Euler with nonlinear reaction (fixed-point iteration) ---
    u = u0.copy()
    v = v0.copy()
    max_fp_iter = 30
    fp_tol = 1e-7

    for n in range(Nt):
        u_old = u.copy()
        v_old = v.copy()
        u_new = u.copy()
        v_new = v.copy()
        for it in range(max_fp_iter):
            Lu = laplacian(u_new)
            Lv = laplacian(v_new)
            uv2 = u_new * v_new**2
            # For backward Euler, the update is:
            # u_new = u_old + dt * (D_u * Lu - uv2 + F*(1-u_new))
            # v_new = v_old + dt * (D_v * Lv + uv2 - (F+k)*v_new)
            # Rearranged for fixed-point:
            u_fp = (u_old + dt * (D_u * Lu - uv2 + F)) / (1 + dt * F)
            v_fp = (v_old + dt * (D_v * Lv + uv2)) / (1 + dt * (F + k))
            # Clamp to physical bounds to avoid negative concentrations
            u_fp = np.clip(u_fp, 0.0, 1.0)
            v_fp = np.clip(v_fp, 0.0, 1.0)
            du = np.max(np.abs(u_fp - u_new))
            dv = np.max(np.abs(v_fp - v_new))
            u_new, v_new = u_fp, v_fp
            if du < fp_tol and dv < fp_tol:
                break
        u = u_new
        v = v_new

    # --- Residual computation ---
    Lu = laplacian(u)
    Lv = laplacian(v)
    uv2 = u * v**2
    # Compute residuals using the PDE at final state (backward difference in time)
    res_u = (u - u0)/dt - D_u * Lu + uv2 - F*(1-u)
    res_v = (v - v0)/dt - D_v * Lv - uv2 + (F+k)*v

    # Output only u and residual for u
    u_out = np.asarray(u, dtype=float)
    residual = np.asarray(res_u, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,
        "coords": {"x": x, "y": y},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result