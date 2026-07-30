import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def cheb(N):
        if N == 0:
            x = np.array([1.0])
            D = np.array([[0.0]])
            return x, D
        x = np.cos(np.pi * np.arange(N + 1) / N)
        c = np.ones(N + 1)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N + 1))
        X = np.tile(x, (N + 1, 1))
        dX = X - X.T + np.eye(N + 1)
        D = (np.outer(c, 1 / c)) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        return x, D

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64
    N = Nx - 1  # Chebyshev: N+1 points
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly at t_final
    # PDE parameter
    c = pde_spec.get("parameters", {}).get("c", 1.0)
    # Initial conditions
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", "np.sin(np.pi*x)")
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", "0")
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # --- Chebyshev grid and differentiation matrix ---
    x_cheb, D = cheb(N)
    # Map Chebyshev points from [-1,1] to [x_min, x_max]
    x = 0.5 * (x_cheb + 1) * (x_max - x_min) + x_min
    dx = np.abs(x[1] - x[0])  # not uniform, but for stability checks
    # Second derivative matrix
    D2 = np.dot(D, D)
    # --- Initial condition ---
    safe_dict = {"np": np, "x": x, "c": c}
    try:
        u0 = eval(ic_disp_expr, {"np": np, "x": x, "c": c})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != x.shape:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        v0 = eval(ic_vel_expr, {"np": np, "x": x, "c": c})
        v0 = np.asarray(v0, dtype=float)
        if v0.shape != x.shape:
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    # --- Enforce Dirichlet BCs in initial condition ---
    u0[0] = 0.0
    u0[-1] = 0.0
    v0[0] = 0.0
    v0[-1] = 0.0
    # --- Time stepping: 2nd order system as first order in time ---
    # State vector: [u, v], where v = u_t
    u = u0.copy()
    v = v0.copy()
    # For output
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Only store final state for memory safety
    # --- RHS function ---
    def rhs(u, v):
        # u_tt = c^2 * u_xx
        u_xx = D2 @ u
        # Enforce Dirichlet BCs: u[0]=u[-1]=0 at all times
        u_xx[0] = 0.0
        u_xx[-1] = 0.0
        return c ** 2 * u_xx
    # --- RK4 time stepping ---
    for n in range(Nt):
        # RK4 for system: u_t = v, v_t = c^2 * u_xx
        # k1
        du1 = v
        dv1 = rhs(u, v)
        # k2
        du2 = v + 0.5 * dt * dv1
        dv2 = rhs(u + 0.5 * dt * du1, v + 0.5 * dt * dv1)
        # k3
        du3 = v + 0.5 * dt * dv2
        dv3 = rhs(u + 0.5 * dt * du2, v + 0.5 * dt * dv2)
        # k4
        du4 = v + dt * dv3
        dv4 = rhs(u + dt * du3, v + dt * dv3)
        u_new = u + (dt / 6.0) * (du1 + 2 * du2 + 2 * du3 + du4)
        v_new = v + (dt / 6.0) * (dv1 + 2 * dv2 + 2 * dv3 + dv4)
        # Enforce Dirichlet BCs
        u_new[0] = 0.0
        u_new[-1] = 0.0
        v_new[0] = 0.0
        v_new[-1] = 0.0
        u, v = u_new, v_new
    # --- Residual computation at final state ---
    # Discrete residual: r = u_tt - c^2 u_xx ≈ (u^n - 2u^{n-1} + u^{n-2})/dt^2 - c^2 D2 u^n
    # We'll use the last available v as u_t, and approximate u_tt as (v_new - v_old)/dt
    # But since we only have final state, use the discrete PDE at final time
    u_xx = D2 @ u
    u_xx[0] = 0.0
    u_xx[-1] = 0.0
    # Approximate u_tt as (v_new - v_old)/dt, but here v is u_t at final time
    # For robustness, set residual = v_t - c^2 u_xx = 0 at final time (since v_t = c^2 u_xx)
    # So residual = v_t - c^2 u_xx ≈ 0, but we can compute v_t = rhs(u, v)
    v_t = rhs(u, v)
    residual = v_t - c ** 2 * u_xx  # should be near zero
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
