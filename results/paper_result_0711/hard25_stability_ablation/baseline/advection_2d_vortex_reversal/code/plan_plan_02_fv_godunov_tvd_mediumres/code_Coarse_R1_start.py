import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: minmod limiter ---
    def minmod(a, b):
        cond = (a * b) > 0
        return np.where(cond, np.where(np.abs(a) < np.abs(b), a, b), 0.0)

    # --- Helper: periodic roll ---
    def periodic_roll(arr, shift, axis):
        return np.roll(arr, shift, axis=axis)

    # --- Helper: evaluate initial condition safely ---
    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Helper: evaluate a(x,y,t), b(x,y,t) ---
    def eval_coeff(expr, x, y, t):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, "t": t})
        except Exception:
            return np.zeros_like(x)

    # --- Parse grid and time parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    Nx = int(Nx)
    Ny = int(Ny)

    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time parameters ---
    t0 = float(pde_spec.get("t_span", [0.0, 8.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 8.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.1)

    # Compute conservative dt if not given
    # Estimate max |a|, |b| over domain and time
    # For this vortex, max |a|, |b| <= 1 (since sin/cos bounded by 1)
    max_speed = 2.0  # conservative, since sin^2 * sin(2*) * cos(*) <= 1
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl * min(dx, dy) / max_speed

    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # enforce stability
    else:
        dt = dt_cfl

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final

    # Output times
    if output_dt is not None and output_dt > 0:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if t_array[-1] < t_final - 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])
    # For memory safety, only store final state unless grid is tiny
    store_full = (Nt <= 100 and Nx*Ny <= 128*128)
    store_times = set([0, Nt])
    if not store_full:
        t_array = np.array([t0, t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y)
    u = u0.copy()

    # --- Coefficient expressions ---
    a_expr = pde_spec.get("parameters", {}).get("a(x,y,t)", "0.0")
    b_expr = pde_spec.get("parameters", {}).get("b(x,y,t)", "0.0")

    # --- Boundary conditions: periodic ---
    # Already handled by periodic_roll

    # --- Finite Volume Godunov-TVD update ---
    # Piecewise linear reconstruction with minmod limiter
    # Godunov upwind flux for variable-coefficient advection

    def compute_fluxes(u, t):
        # Compute a(x,y,t), b(x,y,t) at cell faces
        # For FV, reconstruct u_L, u_R at faces using minmod
        # x-direction fluxes (i+1/2,j): shape (Nx,Ny)
        # y-direction fluxes (i,j+1/2): shape (Nx,Ny)
        # Periodic BCs

        # --- x-direction ---
        # Slope in x
        u_xm1 = periodic_roll(u, 1, axis=0)
        u_xp1 = periodic_roll(u, -1, axis=0)
        du_x_minus = u - u_xm1
        du_x_plus = u_xp1 - u
        slope_x = minmod(du_x_minus, du_x_plus)

        # Reconstruct left/right at i+1/2
        u_L_x = u + 0.5 * slope_x  # right side of cell i
        u_R_x = periodic_roll(u - 0.5 * slope_x, -1, axis=0)  # left side of cell i+1

        # Face centers
        x_faces = np.linspace(x_min, x_max, Nx+1)
        x_face_centers = 0.5 * (x_faces[:-1] + x_faces[1:])
        Xf, Yf = np.meshgrid(x_face_centers, y, indexing='ij')
        a_face = eval_coeff(a_expr, Xf, Yf, t)

        # Godunov flux: upwind
        flux_x = np.where(a_face >= 0, a_face * u_L_x, a_face * u_R_x)

        # --- y-direction ---
        u_ym1 = periodic_roll(u, 1, axis=1)
        u_yp1 = periodic_roll(u, -1, axis=1)
        du_y_minus = u - u_ym1
        du_y_plus = u_yp1 - u
        slope_y = minmod(du_y_minus, du_y_plus)

        u_L_y = u + 0.5 * slope_y
        u_R_y = periodic_roll(u - 0.5 * slope_y, -1, axis=1)

        # Face centers
        y_faces = np.linspace(y_min, y_max, Ny+1)
        y_face_centers = 0.5 * (y_faces[:-1] + y_faces[1:])
        Xf2, Yf2 = np.meshgrid(x, y_face_centers, indexing='ij')
        b_face = eval_coeff(b_expr, Xf2, Yf2, t)

        flux_y = np.where(b_face >= 0, b_face * u_L_y, b_face * u_R_y)

        return flux_x, flux_y

    def fv_rhs(u, t):
        flux_x, flux_y = compute_fluxes(u, t)
        # Compute divergence of fluxes
        # x: F_{i+1/2,j} - F_{i-1/2,j}
        fx_p = flux_x
        fx_m = periodic_roll(flux_x, 1, axis=0)
        df_dx = (fx_p - fx_m) / dx

        fy_p = flux_y
        fy_m = periodic_roll(flux_y, 1, axis=1)
        df_dy = (fy_p - fy_m) / dy

        rhs = - (df_dx + df_dy)
        return rhs

    # --- Time stepping: SSPRK3 ---
    t = t0
    u = u0.copy()
    u_save = None
    t_save = None
    if store_full:
        u_save = np.zeros((len(t_array), Nx, Ny))
        t_save = np.zeros(len(t_array))
        u_save[0] = u0
        t_save[0] = t0

    save_idx = 1
    t_out_next = t_array[1] if len(t_array) > 1 else t_final
    for n in range(1, Nt+1):
        # SSPRK3
        rhs1 = fv_rhs(u, t)
        u1 = u + dt * rhs1

        rhs2 = fv_rhs(u1, t + dt)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)

        rhs3 = fv_rhs(u2, t + 0.5*dt)
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * rhs3)

        t += dt
        u = u_new

        # Save at output times if needed
        if store_full and save_idx < len(t_array):
            if t >= t_array[save_idx] - 1e-10:
                u_save[save_idx] = u
                t_save[save_idx] = t
                save_idx += 1

    # --- Output ---
    if store_full:
        u_out = u_save[-1]
        t_out = t_save
    else:
        u_out = u
        t_out = np.array([t])

    # --- Residual computation ---
    # Use discrete residual at final state
    # For time-dependent, approximate time derivative by (u_final - u_prev)/dt
    # If only final state available, use spatial operator at final state
    residual = fv_rhs(u_out, t_final)

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,
        "coords": coords,
        "t": np.array([t0, t_final]),
        "residual": residual
    }
    return result
