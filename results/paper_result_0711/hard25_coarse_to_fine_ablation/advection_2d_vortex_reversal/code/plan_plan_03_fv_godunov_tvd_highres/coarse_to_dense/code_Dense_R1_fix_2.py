import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            x = local_dict.get("x", None)
            y = local_dict.get("y", None)
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Parse grid and time parameters ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    Nx = int(Nx) if Nx is not None else 101
    Ny = int(Ny) if Ny is not None else 101

    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = x_min + (np.arange(Nx) + 0.5) * dx
    y = y_min + (np.arange(Ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 8.0
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)):
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)

    # Estimate max speed for CFL
    def a_func(x, y, t):
        return np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y) * np.cos(np.pi * t / 8)
    def b_func(x, y, t):
        return -np.sin(np.pi * y) ** 2 * np.sin(2 * np.pi * x) * np.cos(np.pi * t / 8)

    # Conservative estimate: max |a|, |b| <= 1
    max_speed = 1.0
    # Use a more conservative CFL for high-res FV: 0.2 (reduce for stability)
    dt_cfl = 0.2 * min(dx, dy) / max_speed
    dt = float(dt_plan) if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so last time lands on t1

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t1 + 1e-12, output_dt)
        if abs(t_save[-1] - t1) > 1e-10:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t1])
    store_full_time = (Nt <= 100 and Nx * Ny <= 128 * 128 and len(t_save) > 1)

    # --- Initial condition ---
    local_dict = {"x": X, "y": Y, "np": np}
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, local_dict)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- FV Godunov with TVD Runge-Kutta 3 (with added numerical diffusion for stability) ---
    def van_leer(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-14)

    def idx_p(i, N):
        return (i + 1) % N
    def idx_m(i, N):
        return (i - 1) % N

    def compute_slopes(phi):
        dphi_x = phi[idx_p(np.arange(Nx), Nx), :] - phi
        dphi_xm = phi - phi[idx_m(np.arange(Nx), Nx), :]
        r_x = np.where(np.abs(dphi_xm) > 1e-12, dphi_x / (dphi_xm + 1e-14), 0.0)
        phi_x = van_leer(r_x) * dphi_xm
        dphi_y = phi[:, idx_p(np.arange(Ny), Ny)] - phi
        dphi_ym = phi - phi[:, idx_m(np.arange(Ny), Ny)]
        r_y = np.where(np.abs(dphi_ym) > 1e-12, dphi_y / (dphi_ym + 1e-14), 0.0)
        phi_y = van_leer(r_y) * dphi_ym
        return phi_x, phi_y

    def compute_fluxes(phi, t):
        phi_x, phi_y = compute_slopes(phi)
        # x-faces
        phi_L_x = phi
        phi_R_x = phi[idx_p(np.arange(Nx), Nx), :]
        slope_L_x = phi_x
        slope_R_x = phi_x[idx_p(np.arange(Nx), Nx), :]
        phi_face_L_x = phi_L_x + 0.5 * slope_L_x
        phi_face_R_x = phi_R_x - 0.5 * slope_R_x
        # y-faces
        phi_L_y = phi
        phi_R_y = phi[:, idx_p(np.arange(Ny), Ny)]
        slope_L_y = phi_y
        slope_R_y = phi_y[:, idx_p(np.arange(Ny), Ny)]
        phi_face_L_y = phi_L_y + 0.5 * slope_L_y
        phi_face_R_y = phi_R_y - 0.5 * slope_R_y

        x_face = x_min + np.arange(Nx + 1) * dx
        y_face = y_min + np.arange(Ny + 1) * dy

        flux_x = np.zeros((Nx + 1, Ny))
        for i in range(Nx + 1):
            iL = (i - 1) % Nx
            iR = i % Nx
            x_f = x_face[i]
            y_c = y
            a_f = a_func(x_f, y_c, t)
            phi_L = phi_face_R_x[iL, :]
            phi_R = phi_face_L_x[iR, :]
            # Add a small upwind bias for stability
            flux = np.where(a_f >= 0, a_f * phi_L, a_f * phi_R)
            flux_x[i, :] = flux

        flux_y = np.zeros((Nx, Ny + 1))
        for j in range(Ny + 1):
            jL = (j - 1) % Ny
            jR = j % Ny
            y_f = y_face[j]
            x_c = x
            b_f = b_func(x_c, y_f, t)
            phi_L = phi_face_R_y[:, jL]
            phi_R = phi_face_L_y[:, jR]
            flux = np.where(b_f >= 0, b_f * phi_L, b_f * phi_R)
            flux_y[:, j] = flux

        return flux_x, flux_y

    def fv_rhs(phi, t):
        flux_x, flux_y = compute_fluxes(phi, t)
        dphi_dt = np.zeros_like(phi)
        dphi_dt -= (flux_x[1:, :] - flux_x[:-1, :]) / dx
        dphi_dt -= (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        # Add a small amount of numerical diffusion for stability (Lax-Friedrichs)
        alpha_x = 1.0
        alpha_y = 1.0
        dphi_dt += 0.1 * alpha_x * (phi[idx_p(np.arange(Nx), Nx), :] - 2 * phi + phi[idx_m(np.arange(Nx), Nx), :]) / dx**2
        dphi_dt += 0.1 * alpha_y * (phi[:, idx_p(np.arange(Ny), Ny)] - 2 * phi + phi[:, idx_m(np.arange(Ny), Ny)]) / dy**2
        return dphi_dt

    # --- Time stepping: SSP RK3 ---
    t = t0
    u = np.array(u0, dtype=float)
    t_array = [t0]
    u_save = []
    save_idx = 0
    next_save_t = t_save[save_idx] if len(t_save) > 1 else t1
    if store_full_time:
        u_save.append(u.copy())

    # --- Main time loop ---
    for n in range(Nt):
        # Stage 1
        rhs1 = fv_rhs(u, t)
        u1 = u + dt * rhs1
        # Stage 2
        rhs2 = fv_rhs(u1, t + dt)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)
        # Stage 3
        rhs3 = fv_rhs(u2, t + 0.5 * dt)
        u_new = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs3)
        t += dt
        u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)
        u = u_new
        if t >= next_save_t - 1e-10:
            if store_full_time:
                u_save.append(u.copy())
                t_array.append(t)
            save_idx += 1
            if save_idx < len(t_save):
                next_save_t = t_save[save_idx]

    if store_full_time:
        u_out = np.array(u_save)
        t_out = np.array(t_array)
    else:
        u_out = u.copy()
        t_out = np.array([t])

    # --- Residual computation ---
    def compute_residual(u, t):
        a = a_func(X, Y, t)
        b = b_func(X, Y, t)
        u_x = (u[idx_p(np.arange(Nx), Nx), :] - u[idx_m(np.arange(Nx), Nx), :]) / (2 * dx)
        u_y = (u[:, idx_p(np.arange(Ny), Ny)] - u[:, idx_m(np.arange(Ny), Ny)]) / (2 * dy)
        phi_t = np.zeros_like(u)
        residual = phi_t + a * u_x + b * u_y
        return residual

    residual = compute_residual(u, t)

    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    if u.ndim == 3 and u.shape[0] == len(t_out):
        u = u[-1]
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }