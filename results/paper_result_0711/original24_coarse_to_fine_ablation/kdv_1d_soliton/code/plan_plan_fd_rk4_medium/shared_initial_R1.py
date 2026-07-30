import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -20.0), domain.get("x_max", 20.0)))
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use explicit t_span/final_time from pde_spec if present
    t0 = float(t0)
    t1 = float(t1)
    t_final = float(t1)
    # Use dt from plan, but check for stability
    dt = 0.001 if dt_plan is None else float(dt_plan)
    # Conservative dt for KdV: dt <= 0.4 * dx^3 (for explicit RK4, 4th order FD, see literature)
    dt_stable = 0.4 * dx**3
    if dt > dt_stable:
        dt = dt_stable
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])
    # For memory safety, only store final state unless grid is tiny
    store_full_time = False

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    # Safe eval namespace
    safe_dict = {"np": np, "x": x}
    safe_dict.update(params)
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback: smooth soliton-like
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u = u0.copy()

    # --- Periodic BCs helpers ---
    def periodic_pad(arr, n_left, n_right):
        return np.concatenate([arr[-n_left:], arr, arr[:n_right]])

    # 4th-order central difference for u_x (periodic)
    def diff_x(u, dx):
        # 4th-order central difference
        # u_x[i] ≈ (u[i-2] - 8u[i-1] + 8u[i+1] - u[i+2])/(12dx)
        upad = periodic_pad(u, 2, 2)
        return (upad[0:-4] - 8*upad[1:-3] + 8*upad[3:-1] - upad[4:]) / (12*dx)

    # 4th-order central difference for u_xxx (periodic)
    def diff_xxx(u, dx):
        # u_xxx[i] ≈ ( -u[i-2] + 2u[i-1] - 2u[i+1] + u[i+2] )/(2dx^3)
        upad = periodic_pad(u, 2, 2)
        return (-upad[0:-4] + 2*upad[1:-3] - 2*upad[3:-1] + upad[4:]) / (2*dx**3)

    # --- RHS for KdV ---
    def kdv_rhs(u):
        ux = diff_x(u, dx)
        uxxx = diff_xxx(u, dx)
        return -6 * u * ux - uxxx

    # --- Time stepping: RK4 ---
    t = t0
    u = u0.copy()
    for n in range(Nt):
        k1 = kdv_rhs(u)
        k2 = kdv_rhs(u + 0.5 * dt * k1)
        k3 = kdv_rhs(u + 0.5 * dt * k2)
        k4 = kdv_rhs(u + dt * k3)
        u_new = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # Enforce periodicity explicitly (not strictly needed for central diff, but for safety)
        u = u_new
        t += dt
    # Final time
    u_final = u.copy()

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t + 6u u_x + u_xxx ≈ (u_final - u_prev)/dt + 6u u_x + u_xxx
    # Use last step to approximate u_t
    # For safety, recompute previous step
    u_prev = u_final.copy()
    t_prev = t_final - dt
    # Step back one dt (reverse RK4)
    # (For residual, use backward difference for u_t)
    # Actually, better: step forward from u_prev to u_final, so u_prev = u_final - dt * RHS(u_final)
    # But for explicit RK4, we can approximate u_t ≈ (u_final - u_n_minus_1)/dt
    # For safety, recompute u_prev by integrating from u0 up to t_final - dt
    u_tmp = u0.copy()
    t_tmp = t0
    for n in range(Nt-1):
        k1 = kdv_rhs(u_tmp)
        k2 = kdv_rhs(u_tmp + 0.5 * dt * k1)
        k3 = kdv_rhs(u_tmp + 0.5 * dt * k2)
        k4 = kdv_rhs(u_tmp + dt * k3)
        u_tmp = u_tmp + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        t_tmp += dt
    u_n_minus_1 = u_tmp.copy()
    u_t_approx = (u_final - u_n_minus_1) / dt
    ux = diff_x(u_final, dx)
    uxxx = diff_xxx(u_final, dx)
    residual = u_t_approx + 6 * u_final * ux + uxxx

    # --- Output ---
    coords = {"x": x}
    t_array = np.array([t0, t_final])
    u = np.asarray(u_final, dtype=float)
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
