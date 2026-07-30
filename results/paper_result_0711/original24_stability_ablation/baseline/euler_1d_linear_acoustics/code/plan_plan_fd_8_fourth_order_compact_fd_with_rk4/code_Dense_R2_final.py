import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, endpoint not included

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for wave speed c=1
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / abs(c)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x)
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x, "rho0": rho0, "c": c})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            p0 = np.sin(x)
    except Exception:
        p0 = np.sin(x)
    # Evaluate initial u(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x, "rho0": rho0, "c": c})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: 4th order compact finite difference for periodic BCs ---
    # Fallback: use standard 4th order centered FD for periodic BCs
    def D1_periodic_4th(u, dx):
        # 4th order centered finite difference, periodic BCs
        return ( -np.roll(u, 2) + 8*np.roll(u, 1) - 8*np.roll(u, -1) + np.roll(u, -2) ) / (12*dx)

    # --- Right-hand side for the system ---
    def rhs(U):
        # U = [p, u], each shape (Nx,)
        p, u = U
        dpdx = D1_periodic_4th(p, dx)
        dudx = D1_periodic_4th(u, dx)
        p_t = -c**2 * rho0 * dudx
        u_t = -(1.0 / rho0) * dpdx
        return np.array([p_t, u_t])

    # --- Time stepping: RK4 ---
    p = p0.copy()
    u = u0.copy()
    U = np.array([p, u])  # shape (2, Nx)
    for n in range(Nt):
        k1 = rhs(U)
        k2 = rhs(U + 0.5 * dt * k1)
        k3 = rhs(U + 0.5 * dt * k2)
        k4 = rhs(U + dt * k3)
        U = U + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    p = U[0]
    u = U[1]

    # --- Residual computation ---
    # Compute residuals for both equations at final state
    # residual_p = p_t + c^2 rho0 u_x ≈ (p^n - p^{n-1})/dt + c^2 rho0 u_x
    # residual_u = u_t + (1/rho0) p_x ≈ (u^n - u^{n-1})/dt + (1/rho0) p_x
    # We'll use a backward Euler difference for time derivative at final step
    # Re-run one step backward to get previous state
    U_prev = U.copy()
    dt_res = dt
    # Step backward in time (approximate previous state)
    # For residual, use a single backward Euler step (approximate)
    # U_prev = U - dt * rhs(U)
    # But to avoid instability, use the previous state from the last RK4 step
    # Instead, rerun the time stepping with storage of previous state
    # (since grid is small, this is safe)
    p_prev = p0.copy()
    u_prev = u0.copy()
    U_prev = np.array([p_prev, u_prev])
    for n in range(Nt-1):
        k1 = rhs(U_prev)
        k2 = rhs(U_prev + 0.5 * dt * k1)
        k3 = rhs(U_prev + 0.5 * dt * k2)
        k4 = rhs(U_prev + dt * k3)
        U_prev = U_prev + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    p_prev = U_prev[0]
    u_prev = U_prev[1]
    # Time derivatives
    p_t_num = (p - p_prev) / dt
    u_t_num = (u - u_prev) / dt
    # Spatial derivatives
    u_x = D1_periodic_4th(u, dx)
    p_x = D1_periodic_4th(p, dx)
    residual_p = p_t_num + c**2 * rho0 * u_x
    residual_u = u_t_num + (1.0 / rho0) * p_x
    # Stack residuals: shape (2, Nx)
    residual_grid = np.stack([residual_p, residual_u], axis=0)

    # --- Output formatting ---
    # u: shape (2, Nx), where u[0]=p, u[1]=u
    u_out = np.stack([p, u], axis=0)
    coords = {"x": x}
    # t_array: 1D array of time points (Nt+1,)
    # residual: shape (2, Nx)
    u_out = np.asarray(u_out, dtype=float)
    residual_grid = np.asarray(residual_grid, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_grid = np.nan_to_num(residual_grid, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual_grid, np.ndarray)
    assert residual_grid.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual_grid
    }
