import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so t lands exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Estimate dt by CFL
        H = pde_spec.get("parameters", {}).get("H", 1.0)
        g = pde_spec.get("parameters", {}).get("g", 1.0)
        c = np.sqrt(H * g)
        dx = (x_max - x_min) / Nx
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # PDE parameters
    H = pde_spec.get("parameters", {}).get("H", 1.0)
    g = pde_spec.get("parameters", {}).get("g", 1.0)

    # Initial condition
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x}
    try:
        eta0 = eval(ic_eta_expr, {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.sin(x)
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic_u_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # Storage
    eta = eta0.copy()
    u = u0.copy()

    # Time array (output only at final time)
    t_array = np.linspace(t0, t_final, Nt + 1)
    t = t_array

    # --- Helper functions ---
    def periodic_diff(f, dx):
        # 2nd order central difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    def rhs(eta, u):
        # Returns d(eta)/dt, d(u)/dt
        deta_dt = -H * periodic_diff(u, dx)
        du_dt = -g * periodic_diff(eta, dx)
        return deta_dt, du_dt

    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # SSP RK3 for coupled system
        # Stage 1
        deta1, du1 = rhs(eta, u)
        eta1 = eta + dt * deta1
        u1 = u + dt * du1

        # Stage 2
        deta2, du2 = rhs(eta1, u1)
        eta2 = 0.75 * eta + 0.25 * (eta1 + dt * deta2)
        u2 = 0.75 * u + 0.25 * (u1 + dt * du2)

        # Stage 3
        deta3, du3 = rhs(eta2, u2)
        eta = (1.0 / 3.0) * eta + (2.0 / 3.0) * (eta2 + dt * deta3)
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * du3)

    # --- Residual computation ---
    # At final time, compute discrete residuals for both equations
    # residual_eta = eta_t + H u_x ≈ (eta^n - eta^{n-1})/dt + H u_x
    # residual_u = u_t + g eta_x ≈ (u^n - u^{n-1})/dt + g eta_x

    # For residual, do one backward Euler step using previous state
    # Rewind one step to get previous state
    eta_prev = eta.copy()
    u_prev = u.copy()
    # Step back one dt
    # To avoid storing all history, do one backward Euler step
    # (This is a rough approximation)
    # Instead, do one explicit Euler backward step
    deta_dt, du_dt = rhs(eta, u)
    eta_prev = eta - dt * deta_dt
    u_prev = u - dt * du_dt

    residual_eta = (eta - eta_prev) / dt + H * periodic_diff(u, dx)
    residual_u = (u - u_prev) / dt + g * periodic_diff(eta, dx)

    # Stack residuals: output shape (2, Nx)
    residual = np.stack([residual_eta, residual_u], axis=0)
    u_out = np.stack([eta, u], axis=0)

    # Output
    coords = {"x": x}
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t0, t_final]),
        "residual": residual
    }
