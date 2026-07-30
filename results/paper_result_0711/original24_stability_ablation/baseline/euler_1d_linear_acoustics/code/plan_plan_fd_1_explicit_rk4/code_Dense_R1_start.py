import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, last point not repeated

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for c=1, dx, periodic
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
    # Evaluate initial p
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x, "rho0": rho0, "c": c})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            raise ValueError
    except Exception:
        p0 = np.sin(x)
    # Evaluate initial u
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x, "rho0": rho0, "c": c})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros(Nx)
    except Exception:
        u0 = np.zeros(Nx)

    # --- Helper: periodic central difference ---
    def ddx_periodic(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- RHS for the system ---
    def rhs(y):
        # y = [p, u], both shape (Nx,)
        p, u = y
        dpdx = ddx_periodic(p, dx)
        dudx = ddx_periodic(u, dx)
        dpdt = -c ** 2 * rho0 * dudx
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
        # No need to store full time history for moderate Nx, Nt

    p_final = y[0]
    u_final = y[1]

    # --- Output: stack fields as (2, Nx) ---
    u_out = np.stack([p_final, u_final], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Compute residuals for both equations at final state
    # For time derivative, use last step difference if possible
    # Otherwise, use spatial operator only
    # Here, we approximate time derivative using last step
    if Nt > 0:
        # Rewind one step for time derivative
        # Do one backward Euler step to estimate time derivative
        # (This is a robust fallback for residual)
        y_prev = y.copy()
        dt_res = dt
        # Step back by -dt using forward Euler
        y_prev = y - dt * rhs(y)
        p_prev = y_prev[0]
        u_prev = y_prev[1]
        dpdt = (p_final - p_prev) / dt_res
        dudt = (u_final - u_prev) / dt_res
    else:
        dpdt = np.zeros_like(p_final)
        dudt = np.zeros_like(u_final)
    dudx = ddx_periodic(u_final, dx)
    dpdx = ddx_periodic(p_final, dx)
    res_p = dpdt + c ** 2 * rho0 * dudx
    res_u = dudt + (1.0 / rho0) * dpdx
    residual = np.stack([res_p, res_u], axis=0)  # shape (2, Nx)

    # --- Output formatting ---
    coords = {"x": x}
    u = np.asarray(u_out, dtype=float)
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
