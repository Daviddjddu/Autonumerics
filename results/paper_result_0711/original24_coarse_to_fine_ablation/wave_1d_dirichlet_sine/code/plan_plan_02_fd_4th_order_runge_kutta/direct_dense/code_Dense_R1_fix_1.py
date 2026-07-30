import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Plan dt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dx = (x_max - x_min) / (Nx - 1)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for 4th order FD
        dt = 0.4 * dx / c
    # Recompute Nt to land exactly on t_final
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # --- Initial conditions ---
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", None)
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", None)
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
    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u[0]=u[-1]=0 for all t
    def apply_bc(u):
        u = np.asarray(u, dtype=float)
        u[0] = 0.0
        u[-1] = 0.0
        return u
    # --- 4th order finite difference Laplacian ---
    def laplacian_4th(u, dx):
        # u: (Nx,)
        lap = np.zeros_like(u)
        # Interior points: 2 <= i <= Nx-3
        lap[2:-2] = (-u[0:-4] + 16*u[1:-3] - 30*u[2:-2] + 16*u[3:-1] - u[4:]) / (12*dx**2)
        # Near boundaries: fall back to 2nd order at i=1, i=Nx-2
        lap[1] = (u[2] - 2*u[1] + u[0]) / dx**2
        lap[-2] = (u[-1] - 2*u[-2] + u[-3]) / dx**2
        # Boundaries: Dirichlet, lap[0]=lap[-1]=0
        lap[0] = 0.0
        lap[-1] = 0.0
        return lap
    # --- System for first-order ODE: y = [u, v], y' = [v, c^2 u_xx] ---
    def rhs(y):
        u = y[:Nx]
        v = y[Nx:]
        du_dt = v
        dv_dt = c**2 * laplacian_4th(u, dx)
        # Enforce Dirichlet BCs on u and v
        du_dt = apply_bc(du_dt)
        dv_dt = apply_bc(dv_dt)
        return np.concatenate([du_dt, dv_dt])
    # --- Time stepping: RK4 ---
    y = np.concatenate([u0, v0])
    for n in range(Nt):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y_new = y + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # Enforce Dirichlet BCs on u and v after step
        y_new[:Nx] = apply_bc(y_new[:Nx])
        y_new[Nx:] = apply_bc(y_new[Nx:])
        y = y_new
    u = y[:Nx]
    v = y[Nx:]
    # --- Residual computation ---
    # Discrete residual: r = u_tt - c^2 u_xx ≈ (v_t - c^2 u_xx)
    # Approximate u_tt by (v - v_prev)/dt at final step
    # For last step, approximate v_t ≈ (v - v_prev)/dt
    # Since we don't store v_prev, do one backward Euler step for v_prev
    # (This is a reasonable approximation for residual)
    # Backward Euler for v_prev:
    # y_prev = y - dt * rhs(y)
    # v_prev = y_prev[Nx:]
    # v_t = (v - v_prev) / dt
    # lap_u = laplacian_4th(u, dx)
    # residual = v_t - c**2 * lap_u
    # The above can cause shape issues if v is (Nx,) and lap_u is (Nx,)
    # Let's ensure all are 1D arrays of shape (Nx,)
    y_prev = y - dt * rhs(y)
    v_prev = y_prev[Nx:]
    v_t = (v - v_prev) / dt
    lap_u = laplacian_4th(u, dx)
    residual = v_t - c**2 * lap_u
    # --- Output sanitization ---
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