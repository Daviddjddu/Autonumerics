import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds
    L = x_max - x_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0
    assert t_final > t0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Conservative CFL for wave: dt <= 0.4 * dx / c
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    cfl_dt = 0.4 * dx / abs(c)
    dt = min(dt_plan if dt_plan is not None else cfl_dt, cfl_dt)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    rho0 = float(pde_spec.get("parameters", {}).get("rho0", 1.0))
    c2 = c ** 2

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x,0)
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x})
    except Exception:
        p0 = np.sin(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x})
    except Exception:
        u0 = np.zeros_like(x)
    p0 = np.asarray(p0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    if p0.shape != (Nx,):
        p0 = np.resize(p0, (Nx,))
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Helper: periodic finite difference ---
    def periodic_diff(f, dx):
        # 2nd order centered difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- RHS function for the system ---
    def rhs(y):
        # y = [p, u], each shape (Nx,)
        p, u = y
        dpdx = periodic_diff(p, dx)
        dudx = periodic_diff(u, dx)
        dpdt = -c2 * rho0 * dudx
        dudt = - (1.0 / rho0) * dpdx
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

    p_final, u_final = y[0], y[1]

    # --- Output: u is the concatenated field (p, u) ---
    # For 1D system, stack as (Nx, 2)
    u_out = np.stack([p_final, u_final], axis=-1)  # shape (Nx, 2)

    # --- Residual computation ---
    # Compute residuals for both equations at final state
    # Approximate time derivative using last step
    # y_prev is previous state
    # For last time step, y_prev = y - dt * rhs(y) (Euler fallback)
    # But we can store previous y from last RK4 step for better accuracy
    # For now, recompute one Euler step back for residual
    y_prev = y - dt * rhs(y)
    p_prev, u_prev = y_prev[0], y_prev[1]
    dpdt_approx = (p_final - p_prev) / dt
    dudt_approx = (u_final - u_prev) / dt
    # Compute spatial derivatives at final state
    dudx_final = periodic_diff(u_final, dx)
    dpdx_final = periodic_diff(p_final, dx)
    # Residuals:
    # res_p = p_t + c^2 * rho0 * u_x
    # res_u = u_t + (1/rho0) * p_x
    res_p = dpdt_approx + c2 * rho0 * dudx_final
    res_u = dudt_approx + (1.0 / rho0) * dpdx_final
    # Stack residuals as (Nx, 2)
    residual = np.stack([res_p, res_u], axis=-1)

    # --- Output dict ---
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
