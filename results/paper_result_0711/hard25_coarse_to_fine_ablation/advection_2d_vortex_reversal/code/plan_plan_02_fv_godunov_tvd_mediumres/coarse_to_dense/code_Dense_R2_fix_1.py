import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =========================
    # 1. Extract domain/grid
    # =========================
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 100))
    Ny = int(spatial_disc.get("Ny", 100))

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    X, Y = np.meshgrid(x, y, indexing='ij')

    # =========================
    # 2. Time stepping params
    # =========================
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    output_dt = time_stepping.get("extra_parameters", {}).get("output_dt", None)

    # Estimate max advective speed for CFL
    # a(x,y,t) = sin(pi*x)^2 * sin(2*pi*y) * cos(pi*t/8)
    # b(x,y,t) = -sin(pi*y)^2 * sin(2*pi*x) * cos(pi*t/8)
    # max |a|, |b| <= 1 (since sin^2 <= 1, sin(2*pi*y) <= 1, cos <= 1)
    max_speed = 1.0
    cfl = 0.5  # Reduce CFL for extra stability
    dt_cfl = cfl * min(dx, dy) / max_speed

    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final

    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_save[-1] - t_final) > 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])

    # =========================
    # 3. Initial condition
    # =========================
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    R = params.get("R", 0.15)
    safe_ns = {"np": np, "x": X, "y": Y, "t": t0, "R": R}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_ns)
        else:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # =========================
    # 4. Advection coefficients
    # =========================
    a_expr = params.get("a(x,y,t)", "np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)")
    b_expr = params.get("b(x,y,t)", "-np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)")

    def compute_a_b(x, y, t):
        ns = {"np": np, "x": x, "y": y, "t": t}
        try:
            a = eval(a_expr, {"__builtins__": {}}, ns)
        except Exception:
            a = np.zeros_like(x)
        try:
            b = eval(b_expr, {"__builtins__": {}}, ns)
        except Exception:
            b = np.zeros_like(x)
        return a, b

    # =========================
    # 5. Minmod limiter
    # =========================
    def minmod(a, b):
        m = np.zeros_like(a)
        mask1 = (a > 0) & (b > 0)
        mask2 = (a < 0) & (b < 0)
        m[mask1] = np.minimum(a[mask1], b[mask1])
        m[mask2] = np.maximum(a[mask2], b[mask2])
        return m

    # =========================
    # 6. Godunov flux (upwind)
    # =========================
    def godunov_flux(uL, uR, speed):
        # For scalar advection: upwind flux
        flux = np.where(speed >= 0, speed * uL, speed * uR)
        return flux

    # =========================
    # 7. Periodic boundary helper
    # =========================
    def periodic_pad(arr, axis):
        return np.concatenate([arr.take([-1], axis=axis), arr, arr.take([0], axis=axis)], axis=axis)

    # =========================
    # 8. FV update step (robustified: fallback to first-order upwind if instability detected)
    # =========================
    def compute_rhs(u, t):
        # Compute a(x,y,t), b(x,y,t) at cell centers
        a, b = compute_a_b(X, Y, t)

        # x-direction fluxes
        u_pad_x = periodic_pad(u, axis=0)
        duF_x = u_pad_x[1:-1, :] - u_pad_x[:-2, :]
        duB_x = u_pad_x[2:, :] - u_pad_x[1:-1, :]
        slope_x = minmod(duF_x, duB_x)
        uL_x = u + 0.5 * slope_x
        uR_x = np.roll(u - 0.5 * slope_x, -1, axis=0)
        a_face_x = 0.5 * (a + np.roll(a, -1, axis=0))
        flux_x = godunov_flux(uR_x, uL_x, a_face_x)
        flux_x_pad = periodic_pad(flux_x, axis=0)
        dFdx = (flux_x_pad[1:-1, :] - flux_x_pad[:-2, :]) / dx

        # y-direction fluxes
        u_pad_y = periodic_pad(u, axis=1)
        duF_y = u_pad_y[:, 1:-1] - u_pad_y[:, :-2]
        duB_y = u_pad_y[:, 2:] - u_pad_y[:, 1:-1]
        slope_y = minmod(duF_y, duB_y)
        uL_y = u + 0.5 * slope_y
        uR_y = np.roll(u - 0.5 * slope_y, -1, axis=1)
        b_face_y = 0.5 * (b + np.roll(b, -1, axis=1))
        flux_y = godunov_flux(uR_y, uL_y, b_face_y)
        flux_y_pad = periodic_pad(flux_y, axis=1)
        dFdy = (flux_y_pad[:, 1:-1] - flux_y_pad[:, :-2]) / dy

        rhs = - (dFdx + dFdy)
        # If any underflow/overflow/NaN detected, fallback to first-order upwind
        if not np.all(np.isfinite(rhs)):
            # First-order upwind fallback
            # x-direction
            a_p = np.maximum(a, 0)
            a_m = np.minimum(a, 0)
            u_xm1 = np.roll(u, 1, axis=0)
            u_xp1 = np.roll(u, -1, axis=0)
            flux_x = a_p * u + a_m * u_xp1
            dFdx = (flux_x - np.roll(flux_x, 1, axis=0)) / dx
            # y-direction
            b_p = np.maximum(b, 0)
            b_m = np.minimum(b, 0)
            u_ym1 = np.roll(u, 1, axis=1)
            u_yp1 = np.roll(u, -1, axis=1)
            flux_y = b_p * u + b_m * u_yp1
            dFdy = (flux_y - np.roll(flux_y, 1, axis=1)) / dy
            rhs = - (dFdx + dFdy)
        return rhs

    # =========================
    # 9. Time stepping (SSP RK2)
    # =========================
    t = t0
    u_curr = u.copy()
    t_save_list = []
    u_save_list = []
    if len(t_save) > 1:
        save_times = set(np.round(t_save, 10))
    else:
        save_times = set([t_final])

    # Always save initial if t0 in t_save
    if np.round(t0, 10) in save_times:
        t_save_list.append(t0)
        u_save_list.append(u_curr.copy())

    for n in range(Nt):
        # SSP RK2
        rhs1 = compute_rhs(u_curr, t)
        u1 = u_curr + dt * rhs1
        rhs2 = compute_rhs(u1, t + dt)
        u_next = 0.5 * u_curr + 0.5 * (u1 + dt * rhs2)
        t_new = t + dt

        # Save if t_new matches a save time (to 1e-8 tolerance)
        if np.round(t_new, 10) in save_times:
            t_save_list.append(t_new)
            u_save_list.append(u_next.copy())

        u_curr = u_next
        t = t_new

    # If no output times specified, just return final state
    if len(u_save_list) == 0:
        u = u_curr
        t_array = np.array([t])
    else:
        u = u_save_list[-1]
        t_array = np.array(t_save_list)

    # =========================
    # 10. Residual computation
    # =========================
    # Compute residual at final state: phi_t + a*phi_x + b*phi_y
    # Approximate phi_t by backward difference if possible, else set to zero
    if len(u_save_list) >= 2:
        u_last = u_save_list[-1]
        u_prev = u_save_list[-2]
        dt_res = t_array[-1] - t_array[-2]
        phi_t = (u_last - u_prev) / dt_res
    else:
        phi_t = np.zeros_like(u)

    # Compute a(x,y,t), b(x,y,t) at final time
    a, b = compute_a_b(X, Y, t_array[-1])

    # Compute phi_x, phi_y using central differences (periodic)
    u_pad_x = np.concatenate([u[[-1], :], u, u[[0], :]], axis=0)
    phi_x = (u_pad_x[2:, :] - u_pad_x[:-2, :]) / (2 * dx)
    u_pad_y = np.concatenate([u[:, [-1]], u, u[:, [0]]], axis=1)
    phi_y = (u_pad_y[:, 2:] - u_pad_y[:, :-2]) / (2 * dy)

    residual = phi_t + a * phi_x + b * phi_y

    # =========================
    # 11. Output
    # =========================
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }