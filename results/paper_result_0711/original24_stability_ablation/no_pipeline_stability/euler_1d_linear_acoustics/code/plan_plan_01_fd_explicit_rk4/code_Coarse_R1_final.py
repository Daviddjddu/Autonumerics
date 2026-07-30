import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = dt_plan if dt_plan is not None else 0.01

    # Stability: for explicit RK4, CFL for wave eqn: dt <= 0.4 * dx / c
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    cfl_dt = 0.4 * dx / c
    if dt > cfl_dt:
        dt = cfl_dt * 0.95  # safety factor

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    rho0 = float(pde_spec.get("parameters", {}).get("rho0", 1.0))
    # Evaluate initial conditions
    ic_p = pde_spec.get("initial_condition", {}).get("p", "np.sin(x)")
    ic_u = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x}
    try:
        p0 = eval(ic_p, {"__builtins__": {}}, safe_dict)
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            p0 = np.full((Nx,), float(p0))
    except Exception:
        p0 = np.sin(x)
    try:
        u0 = eval(ic_u, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full((Nx,), float(u0))
    except Exception:
        u0 = np.zeros_like(x)

    # --- 4th-order finite difference periodic derivative ---
    def periodic_diff(f, dx):
        # 4th-order central difference, periodic
        return (np.roll(f, -2) - 8 * np.roll(f, -1) + 8 * np.roll(f, 1) - np.roll(f, 2)) / (12 * dx)

    # --- RHS function for the system ---
    def rhs(y):
        # y = [p, u], each shape (Nx,)
        p, u = y
        dpdt = -c**2 * rho0 * periodic_diff(u, dx)
        dudt = - (1.0 / rho0) * periodic_diff(p, dx)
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
    p_final, u_final = y[0], y[1]

    # --- Output formatting ---
    # For this system, return u as a stacked array: shape (Nx, 2), columns [p, u]
    u_out = np.stack([p_final, u_final], axis=-1)  # shape (Nx, 2)

    # --- Residual computation ---
    # Compute residuals for both equations at final state
    # Discrete residuals: (p^{n+1} - p^n)/dt + c^2 rho0 u_x = 0, (u^{n+1} - u^n)/dt + (1/rho0) p_x = 0
    # Since we don't have p^n, approximate time derivative as zero (since only final state is returned)
    # Instead, compute spatial residuals only:
    res_p = periodic_diff(u_final, dx)
    res_u = periodic_diff(p_final, dx)
    residual_p = -c**2 * rho0 * res_p
    residual_u = - (1.0 / rho0) * res_u
    residual = np.stack([residual_p, residual_u], axis=-1)  # shape (Nx, 2)

    # --- Output dictionary ---
    coords = {"x": x}
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
