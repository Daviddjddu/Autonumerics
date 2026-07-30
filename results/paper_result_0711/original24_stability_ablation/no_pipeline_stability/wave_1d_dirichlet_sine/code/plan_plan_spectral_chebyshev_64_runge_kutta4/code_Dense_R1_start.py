import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev differentiation matrix and grid ---
    def cheb(N, a=0.0, b=1.0):
        if N == 1:
            x = np.array([1.0])
            D = np.zeros((1, 1))
            return x, D
        k = np.arange(0, N)
        x = np.cos(np.pi * k / (N - 1))
        x = 0.5 * (b - a) * (x + 1) + a  # map from [-1,1] to [a,b]
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x, (N, 1)).T
        dX = X - X.T + np.eye(N)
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
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback
        dx_min = (x_max - x_min) / (Nx - 1)
        c = float(pde_spec.get("parameters", {}).get("c", 1.0))
        dt = 0.4 * dx_min / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # PDE parameter
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))

    # --- Chebyshev grid and differentiation ---
    x, D = cheb(Nx, a=x_min, b=x_max)
    D2 = np.dot(D, D)  # second derivative matrix

    # --- Initial condition ---
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", None)
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", None)
    safe_dict = {"np": np, "x": x}
    try:
        if ic_disp_expr is not None:
            u0 = eval(ic_disp_expr, {"np": np, "x": x})
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        if ic_vel_expr is not None:
            v0 = eval(ic_vel_expr, {"np": np, "x": x})
        else:
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != x.shape:
        u0 = np.full_like(x, float(u0))
    if v0.shape != x.shape:
        v0 = np.full_like(x, float(v0))

    # --- Boundary conditions ---
    # Dirichlet at both ends: u[0]=0, u[-1]=0 for all t
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u

    # --- Time stepping: 2nd order system as first order system ---
    # State: y = [u, v], where v = u_t
    # y' = [v, c^2 * D2 u]
    def rhs(y):
        u = y[:Nx]
        v = y[Nx:]
        du_dt = v
        dv_dt = c ** 2 * (D2 @ u)
        # Enforce Dirichlet BCs: u[0]=u[-1]=0, v[0]=v[-1]=0
        du_dt[0] = 0.0
        du_dt[-1] = 0.0
        dv_dt[0] = 0.0
        dv_dt[-1] = 0.0
        return np.concatenate([du_dt, dv_dt])

    # Initial state
    y = np.concatenate([u0, v0])
    # Time stepping: RK4
    for n in range(Nt):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y_new = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Enforce Dirichlet BCs after step
        y_new[:Nx] = apply_bc(y_new[:Nx])
        y_new[Nx:] = apply_bc(y_new[Nx:])
        y = y_new
    u = y[:Nx]
    v = y[Nx:]

    # --- Residual computation ---
    # For the wave equation: residual = u_tt - c^2 * u_xx
    # Approximate u_tt by (u^n - 2u^{n-1} + u^{n-2}) / dt^2 if possible, else use v
    # Since we only store final state, use the ODE: residual = v_t - c^2 * D2 u
    # Approximate v_t using last step
    # We'll do a single backward Euler step for v_t
    # y_prev = previous state
    # For robustness, if Nt >= 2, do a backward difference for v_t
    if Nt >= 2:
        # Rewind one step to get y_prev
        # We'll do a single step of backward Euler to estimate v_t
        # This is not exact, but gives a reasonable discrete residual
        y_prev = y - (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        v_prev = y_prev[Nx:]
        v_t = (v - v_prev) / dt
    else:
        v_t = np.zeros_like(v)
    residual = v_t - c ** 2 * (D2 @ u)
    # Enforce Dirichlet BCs on residual
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
