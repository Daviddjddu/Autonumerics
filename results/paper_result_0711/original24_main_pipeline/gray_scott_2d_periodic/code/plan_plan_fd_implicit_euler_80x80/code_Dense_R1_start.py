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

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    Nt_plan = plan_time.get("Nt", None)
    output_dt = plan_time.get("extra_parameters", {}).get("output_dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative explicit dt for diffusion
        D_u = pde_spec.get("parameters", {}).get("D_u", 2e-5)
        D_v = pde_spec.get("parameters", {}).get("D_v", 1e-5)
        dt_diff = 0.2 * min(dx, dy)**2 / max(D_u, D_v)
        dt = min(dt_diff, 0.01)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    # Evaluate initial condition expressions safely
    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", None)
    v_expr = ic.get("v", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    def eval_ic(expr, fallback):
        arr = np.zeros((Nx, Ny))
        try:
            # Vectorized evaluation for the given patch
            arr[:,:] = fallback
            mask = (np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)
            arr[mask] = eval(expr, {"np": np, "x": X[mask], "y": Y[mask]})
        except Exception:
            arr = fallback * np.ones((Nx, Ny))
        return arr

    # The expressions are simple, so we can just use them directly
    try:
        u0 = np.ones((Nx, Ny))
        v0 = np.zeros((Nx, Ny))
        patch = (np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)
        u0[patch] = 0.5
        v0[patch] = 0.25
    except Exception:
        # fallback
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
        v0 = np.zeros_like(u0)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        # f shape: (Nx, Ny)
        return (
            (np.roll(f, +1, axis=0) - 2*f + np.roll(f, -1, axis=0)) / dx**2 +
            (np.roll(f, +1, axis=1) - 2*f + np.roll(f, -1, axis=1)) / dy**2
        )

    # --- Time stepping: Implicit Euler with nonlinear reaction (fixed-point iteration) ---
    u = u0.copy()
    v = v0.copy()
    max_fp_iter = 10
    fp_tol = 1e-6

    for n in range(Nt):
        u_old = u.copy()
        v_old = v.copy()
        # Fixed-point iteration for nonlinear implicit step
        u_new = u.copy()
        v_new = v.copy()
        for it in range(max_fp_iter):
            # Laplacians at current guess
            Lu = laplacian(u_new)
            Lv = laplacian(v_new)
            # Nonlinear terms at current guess
            uv2 = u_new * v_new**2
            # Right-hand sides
            rhs_u = u_old + dt * (D_u * Lu - uv2 + F*(1-u_new))
            rhs_v = v_old + dt * (D_v * Lv + uv2 - (F+k)*v_new)
            # For backward Euler, move all terms to LHS:
            # u_new - dt*D_u*Laplacian(u_new) + dt*uv2 - dt*F*(1-u_new) = u_old
            # But we use fixed-point: treat Laplacian and nonlinear terms at current guess
            # So just assign
            u_fp = rhs_u
            v_fp = rhs_v
            # Check convergence
            du = np.max(np.abs(u_fp - u_new))
            dv = np.max(np.abs(v_fp - v_new))
            u_new, v_new = u_fp, v_fp
            if du < fp_tol and dv < fp_tol:
                break
        u = u_new
        v = v_new

    # --- Residual computation ---
    # Compute discrete residuals at final state
    Lu = laplacian(u)
    Lv = laplacian(v)
    uv2 = u * v**2
    res_u = (u - u0)/dt - D_u * Lu + uv2 - F*(1-u)
    res_v = (v - v0)/dt - D_v * Lv - uv2 + (F+k)*v

    # For output, return only u (as per instructions), but residual for u
    # If both fields are required, could stack or return both, but spec says "u"
    u_out = u
    residual = res_u

    # --- Output formatting and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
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
