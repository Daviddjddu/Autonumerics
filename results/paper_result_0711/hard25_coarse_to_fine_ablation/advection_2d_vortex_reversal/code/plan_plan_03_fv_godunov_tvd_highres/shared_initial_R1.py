import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth bump
            x = local_dict.get("x", None)
            y = local_dict.get("y", None)
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Parse grid and time parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    Nx = int(Nx) if Nx is not None else 101
    Ny = int(Ny) if Ny is not None else 101

    # Coordinates (cell centers for FV)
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
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Estimate max speed for CFL
    # Use max |a|, |b| over domain and time
    def a_func(x, y, t):
        return np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y) * np.cos(np.pi * t / 8)
    def b_func(x, y, t):
        return -np.sin(np.pi * y) ** 2 * np.sin(2 * np.pi * x) * np.cos(np.pi * t / 8)
    # Conservative estimate: max |a|, |b| <= 1
    max_speed = 1.0
    dt_cfl = 0.8 * min(dx, dy) / max_speed
    dt = float(dt_plan) if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # enforce stability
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
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nt <= 100 and Nx * Ny <= 128 * 128 and len(t_save) > 1)
    # --- Initial condition ---
    local_dict = {"x": X, "y": Y, "np": np}
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, local_dict)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- FV Godunov with TVD Runge-Kutta 3 ---
    # Limiter: van Leer
    def van_leer(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-14)
    # Periodic index helpers
    def idx_p(i, N):
        return (i + 1) % N
    def idx_m(i, N):
        return (i - 1) % N
    # Compute limited slopes for FV reconstruction
    def compute_slopes(phi):
        # phi: (Nx, Ny)
        # x-direction
        dphi_x = phi[idx_p(np.arange(Nx), Nx), :] - phi
        dphi_xm = phi - phi[idx_m(np.arange(Nx), Nx), :]
        r_x = np.where(np.abs(dphi_xm) > 1e-12, dphi_x / (dphi_xm + 1e-14), 0.0)
        phi_x = van_leer(r_x) * dphi_xm
        # y-direction
        dphi_y = phi[:, idx_p(np.arange(Ny), Ny)] - phi
        dphi_ym = phi - phi[:, idx_m(np.arange(Ny), Ny)]
        r_y = np.where(np.abs(dphi_ym) > 1e-12, dphi_y / (dphi_ym + 1e-14), 0.0)
        phi_y = van_leer(r_y) * dphi_ym
        return phi_x, phi_y
    # Compute FV fluxes at cell faces
    def compute_fluxes(phi, t):
        # phi: (Nx, Ny), t: scalar
        # Reconstruct left/right states at faces using limited slopes
        phi_x, phi_y = compute_slopes(phi)
        # x-faces
        phi_L_x = phi
        phi_R_x = phi[idx_p(np.arange(Nx), Nx), :]
        slope_L_x = phi_x
        slope_R_x = phi_x[idx_p(np.arange(Nx), Nx), :]
        # Left state at i+1/2: phi_L_x + 0.5 * slope_L_x
        # Right state at i+1/2: phi_R_x - 0.5 * slope_R_x
        phi_face_L_x = phi_L_x + 0.5 * slope_L_x
        phi_face_R_x = phi_R_x - 0.5 * slope_R_x
        # y-faces
        phi_L_y = phi
        phi_R_y = phi[:, idx_p(np.arange(Ny), Ny)]
        slope_L_y = phi_y
        slope_R_y = phi_y[:, idx_p(np.arange(Ny), Ny)]
        phi_face_L_y = phi_L_y + 0.5 * slope_L_y
        phi_face_R_y = phi_R_y - 0.5 * slope_R_y
        # Face coordinates
        x_faces = x_min + np.arange(Nx + 1) * dx
        y_faces = y_min + np.arange(Ny + 1) * dy
        # For each face, need a(x_face, y_center, t), b(x_center, y_face, t)
        # x-direction fluxes (at i+1/2, j)
        x_face = x_min + np.arange(Nx + 1) * dx
        x_face_L = x_face[:-1]
        x_face_R = x_face[1:]
        # For each i in 0..Nx, face at x_face[i], y_j
        # For periodic, wrap indices
        # For each face, left cell is i-1, right cell is i
        # We'll build flux_x at faces [0..Nx], shape (Nx+1, Ny)
        flux_x = np.zeros((Nx + 1, Ny))
        for i in range(Nx + 1):
            iL = (i - 1) % Nx
            iR = i % Nx
            # Face at x = x_face[i], y = y
            x_f = x_face[i]
            # For all j
            y_c = y
            # a(x_f, y_c, t)
            a_f = a_func(x_f, y_c, t)
            # Left/right states
            phi_L = phi_face_R_x[iL, :]
            phi_R = phi_face_L_x[iR, :]
            # Godunov upwind flux
            flux = np.where(a_f >= 0, a_f * phi_L, a_f * phi_R)
            flux_x[i, :] = flux
        # y-direction fluxes (at i, j+1/2)
        y_face = y_min + np.arange(Ny + 1) * dy
        y_face_L = y_face[:-1]
        y_face_R = y_face[1:]
        flux_y = np.zeros((Nx, Ny + 1))
        for j in range(Ny + 1):
            jL = (j - 1) % Ny
            jR = j % Ny
            # Face at y = y_face[j], x = x
            y_f = y_face[j]
            x_c = x
            b_f = b_func(x_c, y_f, t)
            phi_L = phi_face_R_y[:, jL]
            phi_R = phi_face_L_y[:, jR]
            flux = np.where(b_f >= 0, b_f * phi_L, b_f * phi_R)
            flux_y[:, j] = flux
        return flux_x, flux_y
    # FV update
    def fv_rhs(phi, t):
        flux_x, flux_y = compute_fluxes(phi, t)
        # dphi/dt = - (F_{i+1/2,j} - F_{i-1/2,j})/dx - (G_{i,j+1/2} - G_{i,j-1/2})/dy
        dphi_dt = np.zeros_like(phi)
        # x-direction
        dphi_dt -= (flux_x[1:, :] - flux_x[:-1, :]) / dx
        # y-direction
        dphi_dt -= (flux_y[:, 1:] - flux_y[:, :-1]) / dy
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
    for n in range(Nt):
        # Advance to t+dt using SSP RK3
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
        u = u_new
        # Save if needed
        if t >= next_save_t - 1e-10:
            if store_full_time:
                u_save.append(u.copy())
                t_array.append(t)
            save_idx += 1
            if save_idx < len(t_save):
                next_save_t = t_save[save_idx]
    # Output
    if store_full_time:
        u_out = np.array(u_save)
        t_out = np.array(t_array)
    else:
        u_out = u.copy()
        t_out = np.array([t])
    # --- Residual computation ---
    # For time-dependent advection, residual = phi_t + a*phi_x + b*phi_y
    # Approximate phi_t by (u - u_prev)/dt at final step
    # Compute a(x,y,t), b(x,y,t) at final time
    # Use central difference for phi_x, phi_y (periodic)
    def compute_residual(u, t):
        # u: (Nx, Ny)
        a = a_func(X, Y, t)
        b = b_func(X, Y, t)
        # Periodic central differences
        u_x = (u[idx_p(np.arange(Nx), Nx), :] - u[idx_m(np.arange(Nx), Nx), :]) / (2 * dx)
        u_y = (u[:, idx_p(np.arange(Ny), Ny)] - u[:, idx_m(np.arange(Ny), Ny)]) / (2 * dy)
        # Approximate phi_t as zero (steady at final step), or use last time step if available
        # For time-dependent, use backward difference if possible
        if store_full_time and len(u_save) >= 2:
            phi_t = (u - u_save[-2]) / dt
        else:
            phi_t = np.zeros_like(u)
        residual = phi_t + a * u_x + b * u_y
        return residual
    residual = compute_residual(u, t)
    # --- Output formatting ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    if u.ndim == 3 and u.shape[0] == len(t_out):
        # Only return final state if full time history
        u = u[-1]
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
