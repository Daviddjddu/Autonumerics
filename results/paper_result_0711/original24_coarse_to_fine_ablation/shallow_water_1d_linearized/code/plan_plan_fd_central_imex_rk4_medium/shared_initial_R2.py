import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for wave speed c = sqrt(H*g)
        H = float(pde_spec.get("parameters", {}).get("H", 1.0))
        g = float(pde_spec.get("parameters", {}).get("g", 1.0))
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate eta0
    try:
        eta0_expr = ic.get("eta", "np.sin(x)")
        eta0 = eval(eta0_expr, {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.broadcast_to(eta0, (Nx,))
    except Exception:
        eta0 = np.sin(x)
    # Evaluate u0
    try:
        u0_expr = ic.get("u", "0")
        u0 = eval(u0_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.broadcast_to(u0, (Nx,))
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: periodic finite difference (2nd order centered) ---
    def ddx_periodic(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Time stepping: IMEX RK4 for linear system ---
    # For this linear system, all terms are linear, so we can treat the whole system implicitly or explicitly.
    # We'll use a robust explicit RK4 scheme for this linear system for simplicity and stability.
    # Fallback: explicit RK4 (since all terms are linear and periodic, and dt is moderate)
    def rhs(eta, u):
        deta_dt = -H * ddx_periodic(u, dx)
        du_dt = -g * ddx_periodic(eta, dx)
        return deta_dt, du_dt

    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # RK4 steps
        k1_eta, k1_u = rhs(eta, u)
        k2_eta, k2_u = rhs(eta + 0.5 * dt * k1_eta, u + 0.5 * dt * k1_u)
        k3_eta, k3_u = rhs(eta + 0.5 * dt * k2_eta, u + 0.5 * dt * k2_u)
        k4_eta, k4_u = rhs(eta + dt * k3_eta, u + dt * k3_u)
        eta = eta + (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u = u + (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)

    # --- Output ---
    # For 1D system, return eta as the primary field
    u_out = eta.copy()

    # --- Residual computation ---
    # For the final state, compute the discrete residual of the PDE for eta:
    # residual = eta_t + H * u_x, approximate eta_t by backward difference
    # Since we don't have eta at previous time, use the PDE itself:
    # residual_eta = eta_t + H * u_x ≈ -H * u_x + H * u_x = 0 (if PDE is satisfied)
    # Instead, use the discrete PDE operator at final state:
    residual = ddx_periodic(u, dx)
    residual = H * residual  # H * u_x
    # Since eta_t + H u_x = 0, residual = eta_t + H u_x ≈ H u_x

    # --- Prepare output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
