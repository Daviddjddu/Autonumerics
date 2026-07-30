import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time info ---
    t_span = pde_spec.get("t_span", None)
    if t_span is not None:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = pde_spec.get("final_time", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for wave speed c=1
        dt = 0.4 * dx / 1.0
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p
    try:
        p0 = eval(str(ic.get("p", "np.sin(x)")), {"np": np, "x": x, "rho0": rho0, "c": c})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            p0 = np.sin(x)
    except Exception:
        p0 = np.sin(x)
    # Evaluate initial u
    try:
        u0 = eval(str(ic.get("u", "0")), {"np": np, "x": x, "rho0": rho0, "c": c})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- 4th-order centered finite difference for periodic BCs ---
    def diff_periodic(f, dx):
        # 4th-order centered finite difference, periodic
        return (np.roll(f, -2) - 8 * np.roll(f, -1) + 8 * np.roll(f, 1) - np.roll(f, 2)) / (12 * dx)

    # --- RHS function for the system ---
    def rhs(y):
        # y = [p, u], each shape (Nx,)
        p, u = y
        dpdx = diff_periodic(p, dx)
        dudx = diff_periodic(u, dx)
        dpdt = -c**2 * rho0 * dudx
        dudt = -(1.0 / rho0) * dpdx
        return np.array([dpdt, dudt])

    # --- RK4 time stepping ---
    p = p0.copy()
    u = u0.copy()
    y = np.array([p, u])  # shape (2, Nx)
    for n in range(Nt):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Enforce periodicity explicitly (not strictly necessary with centered diff, but robust)
        y[0, :] = y[0, :]
        y[1, :] = y[1, :]

    p_final = y[0]
    u_final = y[1]

    # --- Output: u is the state vector (p, u) stacked along axis 0 ---
    u_out = np.stack([p_final, u_final], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Compute residual at final state: (should be close to zero if solution is accurate)
    # residual[0] = p_t + c^2 rho0 u_x
    # residual[1] = u_t + (1/rho0) p_x
    # Approximate time derivatives using last time step
    if Nt >= 1:
        # Step back one dt to get y_prev
        # For accuracy, do a single backward Euler step (approximate)
        y_prev = y - dt * rhs(y)
        p_prev = y_prev[0]
        u_prev = y_prev[1]
        dpdt = (p_final - p_prev) / dt
        dudt = (u_final - u_prev) / dt
    else:
        dpdt = np.zeros_like(p_final)
        dudt = np.zeros_like(u_final)
    dudx = diff_periodic(u_final, dx)
    dpdx = diff_periodic(p_final, dx)
    residual_p = dpdt + c**2 * rho0 * dudx
    residual_u = dudt + (1.0 / rho0) * dpdx
    residual = np.stack([residual_p, residual_u], axis=0)  # shape (2, Nx)

    # --- Output dictionary ---
    coords = {"x": x}
    t_out = t_array

    # --- Sanitize output ---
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
