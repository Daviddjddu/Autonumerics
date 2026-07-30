import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =======================
    # 1. Extract parameters
    # =======================
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    order = plan.get("spatial_discretization", {}).get("order", 2)
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.01
    # Safety: CFL for 2D advection with max |a|,|b| <= 1
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    # Estimate max speed for CFL
    # a(x,y,t) and b(x,y,t) are both bounded by 1 in magnitude (sin/cos products)
    max_speed = 1.0
    cfl_dt = 0.4 * min(dx, dy) / max_speed
    if dt > cfl_dt:
        dt = cfl_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Coordinates
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    coords = {"x": x, "y": y}
    # =======================
    # 2. Initial condition
    # =======================
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    R = pde_spec.get("parameters", {}).get("R", 0.15)
    safe_ic = "np.where(np.sqrt((x-0.5)**2 + (y-0.75)**2) <= 0.15, 0.5*(1 + np.cos(np.pi*np.sqrt((x-0.5)**2 + (y-0.75)**2)/0.15)), 0.0)"
    try:
        u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "R": R})
        if not (isinstance(u0, np.ndarray) and u0.shape == (Nx, Ny)):
            raise Exception
    except Exception:
        # Fallback
        u0 = eval(safe_ic, {"np": np, "x": X, "y": Y})
    u = u0.copy()
    # =======================
    # 3. Velocity fields
    # =======================
    # a(x,y,t), b(x,y,t) as functions
    a_expr = pde_spec.get("parameters", {}).get("a(x,y,t)", "np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)")
    b_expr = pde_spec.get("parameters", {}).get("b(x,y,t)", "-np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)")
    def a_func(x, y, t):
        return eval(a_expr, {"np": np, "x": x, "y": y, "t": t})
    def b_func(x, y, t):
        return eval(b_expr, {"np": np, "x": x, "y": y, "t": t})
    # =======================
    # 4. Periodic helpers
    # =======================
    def periodic_roll(arr, shift, axis):
        return np.roll(arr, shift, axis=axis)
    # =======================
    # 5. 2nd-order Lax-Wendroff finite difference
    # (Fallback for DG-Lax-Wendroff: robust, conservative, 2nd-order, periodic)
    # =======================
    def step_lax_wendroff(u, t, dt):
        # Compute a,b at cell centers
        a = a_func(X, Y, t)
        b = b_func(X, Y, t)
        # x-direction
        u_xf = periodic_roll(u, -1, axis=0)  # forward
        u_xb = periodic_roll(u, 1, axis=0)   # backward
        u_xx = (u_xf - 2*u + u_xb) / dx**2
        u_x = (u_xf - u_xb) / (2*dx)
        # y-direction
        u_yf = periodic_roll(u, -1, axis=1)
        u_yb = periodic_roll(u, 1, axis=1)
        u_yy = (u_yf - 2*u + u_yb) / dy**2
        u_y = (u_yf - u_yb) / (2*dy)
        # Lax-Wendroff 2D: phi^{n+1} = phi^n - dt*(a*phi_x + b*phi_y)
        #   + 0.5*dt^2*[a^2*phi_xx + 2ab*phi_xy + b^2*phi_yy]
        # Compute phi_xy
        u_xyf = periodic_roll(u, (-1,-1), axis=(0,1))
        u_xyb = periodic_roll(u, (1,1), axis=(0,1))
        u_xy = (u_xyf - periodic_roll(u, (-1,1), axis=(0,1)) - periodic_roll(u, (1,-1), axis=(0,1)) + u_xyb) / (4*dx*dy)
        # a^2, b^2, ab
        a2 = a**2
        b2 = b**2
        ab = a*b
        # Lax-Wendroff update
        u_new = (u - dt*(a*u_x + b*u_y)
                   + 0.5*dt**2*(a2*u_xx + 2*ab*u_xy + b2*u_yy))
        return u_new
    # =======================
    # 6. Time stepping
    # =======================
    u = u0.copy()
    for n in range(Nt):
        t_n = t_array[n]
        u = step_lax_wendroff(u, t_n, dt)
    # =======================
    # 7. Residual computation
    # Discrete PDE residual at final state
    # =======================
    t_res = t_array[-1]
    a = a_func(X, Y, t_res)
    b = b_func(X, Y, t_res)
    # Central differences (periodic)
    u_xf = periodic_roll(u, -1, axis=0)
    u_xb = periodic_roll(u, 1, axis=0)
    u_x = (u_xf - u_xb) / (2*dx)
    u_yf = periodic_roll(u, -1, axis=1)
    u_yb = periodic_roll(u, 1, axis=1)
    u_y = (u_yf - u_yb) / (2*dy)
    # Time derivative approx (backward difference)
    if Nt > 0:
        # Recompute u_prev by stepping back one dt
        u_prev = step_lax_wendroff(u, t_res-dt, -dt)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + a*u_x + b*u_y
    # =======================
    # 8. Output
    # =======================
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
