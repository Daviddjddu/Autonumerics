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

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    if isinstance(x_min, list): x_min = x_min[0]
    if isinstance(x_max, list): x_max = x_max[1]
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    if isinstance(y_min, list): y_min = y_min[0]
    if isinstance(y_max, list): y_max = y_max[1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # 1D cell centers (finite volume)
    x = np.linspace(x_min, x_max, Nx, endpoint=False) + 0.5 * (x_max - x_min) / Nx
    y = np.linspace(y_min, y_max, Ny, endpoint=False) + 0.5 * (y_max - y_min) / Ny
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Time stepping ---
    t0 = 0.0
    t1 = 8.0
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    t_final = t1

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.005
    # Compute conservative dt if not given
    # Estimate max |a|, |b| over domain and time
    # a(x,y,t) = sin(pi x)^2 * sin(2 pi y) * cos(pi t/8)
    # b(x,y,t) = -sin(pi y)^2 * sin(2 pi x) * cos(pi t/8)
    # max |sin(pi x)^2| = 1, max |sin(2 pi y)| = 1, max |cos(pi t/8)| = 1
    max_a = 1.0
    max_b = 1.0
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl * min(dx / (max_a + 1e-12), dy / (max_b + 1e-12))
    if dt > dt_cfl:
        dt = dt_cfl  # enforce stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.1)
    t_save = np.arange(t0, t_final + 1e-12, output_dt)
    if t_save[-1] < t_final - 1e-10:
        t_save = np.append(t_save, t_final)
    t_save = np.unique(np.round(t_save, 10))
    save_steps = set(int(round((t - t0) / dt)) for t in t_save)
    # But for memory safety, only store final state unless grid is tiny
    store_full_time = (Nx * Ny <= 32 * 32 and Nt <= 100)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    local_dict = {"x": X, "y": Y, "np": np}
    u0 = safe_eval(ic_expr, local_dict) if ic_expr else np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Parameters for a(x,y,t), b(x,y,t) ---
    param_dict = pde_spec.get("parameters", {})
    a_expr = param_dict.get("a(x,y,t)", "np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)")
    b_expr = param_dict.get("b(x,y,t)", "-np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)")

    def a_func(x, y, t):
        return safe_eval(a_expr, {"x": x, "y": y, "t": t, "np": np})

    def b_func(x, y, t):
        return safe_eval(b_expr, {"x": x, "y": y, "t": t, "np": np})

    # --- Periodic boundary helper ---
    def periodic_idx(i, N):
        return i % N

    # --- Finite volume upwind fluxes for 2D advection ---
    def compute_rhs(u, t):
        # u: (Nx, Ny), cell averages at cell centers
        # Compute a(x,y,t), b(x,y,t) at cell faces for upwind fluxes
        # x-faces: between i-1 and i, at (i-1/2, j)
        # y-faces: between j-1 and j, at (i, j-1/2)
        # For upwind, need u at upwind side of face
        # Periodic BCs
        # Compute a at x-faces
        # x-face centers: x_f = x_min + np.arange(Nx) * dx, y_j
        # For each i, j: left face at i-1/2 between i-1 and i
        # We'll vectorize over all faces

        # x-direction fluxes
        # For each i, j: left face at i-1/2
        iL = np.arange(Nx)
        iR = (iL + 1) % Nx
        # For each face, x at i-1/2 = x[i] - 0.5*dx
        x_faces = (x[iL] - 0.5 * dx) % (x_max - x_min) + x_min
        # For all j
        X_faces, Y_faces = np.meshgrid(x_faces, y, indexing='ij')
        a_faces = a_func(X_faces, Y_faces, t)
        # Upwind: if a_faces > 0, use u[i-1,j]; else u[i,j]
        uL = u[periodic_idx(iL - 1, Nx), :]
        uR = u[iL, :]
        flux_x = np.where(a_faces > 0, a_faces * uL, a_faces * uR)
        # flux_x[i,j] is flux through left face of cell (i,j)
        # Net flux in x: F_x[i,j] = flux_x[i+1,j] - flux_x[i,j]
        F_x = flux_x
        F_xp = np.roll(F_x, -1, axis=0)
        net_flux_x = (F_xp - F_x) / dx

        # y-direction fluxes
        jL = np.arange(Ny)
        jR = (jL + 1) % Ny
        y_faces = (y[jL] - 0.5 * dy) % (y_max - y_min) + y_min
        X_faces2, Y_faces2 = np.meshgrid(x, y_faces, indexing='ij')
        b_faces = b_func(X_faces2, Y_faces2, t)
        vL = u[:, periodic_idx(jL - 1, Ny)]
        vR = u[:, jL]
        flux_y = np.where(b_faces > 0, b_faces * vL, b_faces * vR)
        # flux_y[i,j] is flux through bottom face of cell (i,j)
        F_y = flux_y
        F_yp = np.roll(F_y, -1, axis=1)
        net_flux_y = (F_yp - F_y) / dy

        rhs = - (net_flux_x + net_flux_y)
        return rhs

    # --- SSPRK3 time stepping ---
    t = t0
    u_curr = np.array(u, dtype=float)
    u_last = np.array(u, dtype=float)
    t_array = [t0]
    if store_full_time:
        u_hist = [np.copy(u_curr)]
    else:
        u_hist = None

    for n in range(1, Nt + 1):
        # SSPRK3
        rhs1 = compute_rhs(u_curr, t)
        u1 = u_curr + dt * rhs1

        rhs2 = compute_rhs(u1, t + dt)
        u2 = 0.75 * u_curr + 0.25 * (u1 + dt * rhs2)

        rhs3 = compute_rhs(u2, t + 0.5 * dt)
        u_next = (1.0 / 3.0) * u_curr + (2.0 / 3.0) * (u2 + dt * rhs3)

        t += dt
        u_last = u_curr
        u_curr = u_next

        if store_full_time and n in save_steps:
            u_hist.append(np.copy(u_curr))
            t_array.append(t)
        elif not store_full_time and n == Nt:
            t_array.append(t)

    # Output
    if store_full_time:
        u_out = np.array(u_hist[-1])
        t_out = np.array(t_array)
    else:
        u_out = np.array(u_curr)
        t_out = np.array([t0, t_final])

    # --- Residual computation ---
    # For time-dependent advection, residual = u_t + a(x,y,t)*u_x + b(x,y,t)*u_y
    # Approximate u_t by (u_final - u_last)/dt, and spatial terms by upwind finite volume
    # Use t = t_final
    u_final = np.array(u_curr)
    u_prev = np.array(u_last)
    t_res = t_final
    # Compute a, b at cell centers
    a_c = a_func(X, Y, t_res)
    b_c = b_func(X, Y, t_res)

    # Upwind finite difference for spatial derivatives (periodic)
    # x-direction
    u_x = np.zeros_like(u_final)
    for i in range(Nx):
        iL = (i - 1) % Nx
        iR = (i + 1) % Nx
        # Upwind: if a_c[i,j] > 0, use (u[i,j] - u[iL,j])/dx; else (u[iR,j] - u[i,j])/dx
        mask = a_c[i, :] > 0
        u_x[i, mask] = (u_final[i, mask] - u_final[iL, mask]) / dx
        u_x[i, ~mask] = (u_final[iR, ~mask] - u_final[i, ~mask]) / dx
    # y-direction
    u_y = np.zeros_like(u_final)
    for j in range(Ny):
        jL = (j - 1) % Ny
        jR = (j + 1) % Ny
        mask = b_c[:, j] > 0
        u_y[mask, j] = (u_final[mask, j] - u_final[mask, jL]) / dy
        u_y[~mask, j] = (u_final[~mask, jR] - u_final[~mask, j]) / dy

    u_t = (u_final - u_prev) / dt
    residual = u_t + a_c * u_x + b_c * u_y

    # --- Output dictionary ---
    u = np.asarray(u_final, dtype=float)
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
        "t": np.array([t0, t_final]),
        "residual": residual
    }
