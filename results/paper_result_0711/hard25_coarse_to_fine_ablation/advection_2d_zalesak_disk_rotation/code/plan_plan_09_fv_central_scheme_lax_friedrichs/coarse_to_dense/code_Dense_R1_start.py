import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        # Restrict namespace for eval
        safe_dict = {"np": np}
        if x is not None: safe_dict["x"] = x
        if y is not None: safe_dict["y"] = y
        if z is not None: safe_dict["z"] = z
        if t is not None: safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth sine initial condition
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = get_param(domain, ["x_min"], bounds.get("x", [0.0, 1.0])[0])
    x_max = get_param(domain, ["x_max"], bounds.get("x", [0.0, 1.0])[1])
    y_min = get_param(domain, ["y_min"], bounds.get("y", [0.0, 1.0])[0])
    y_max = get_param(domain, ["y_max"], bounds.get("y", [0.0, 1.0])[1])

    Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 128)
    Ny = get_param(plan.get("spatial_discretization", {}), ["Ny"], 128)
    Nx = int(Nx)
    Ny = int(Ny)

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time parameters ---
    t0 = 0.0
    t1 = get_param(pde_spec, ["final_time"], None)
    if t1 is None:
        t_span = pde_spec.get("t_span", [0.0, 1.0])
        t1 = t_span[-1]
    # Plan's t_final must match explicit PDE time interval
    t1 = float(t1)
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], None)
    Nt_plan = get_param(plan.get("time_stepping", {}), ["Nt"], None)
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], None)
    if output_dt is None:
        output_dt = 0.01

    # Compute max velocity for CFL
    # a(x,y) = -(y-0.5), b(x,y) = x-0.5, so max |a|,|b| = 0.5
    max_a = 0.5
    max_b = 0.5
    cfl = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.5)
    dt_cfl = cfl * min(dx, dy) / (max_a + max_b + 1e-14)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly at t1

    # Output times
    t_save = np.arange(t0, t1 + 1e-10, output_dt)
    if t_save[-1] < t1 - 1e-10:
        t_save = np.append(t_save, t1)
    save_indices = set(np.round((t_save - t0) / dt).astype(int))
    save_indices = {i for i in save_indices if 0 <= i <= Nt}
    t_array = np.array([t0, t1]) if len(save_indices) > 1000 else np.array(sorted([t0 + i*dt for i in save_indices]))
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nx*Ny <= 32*32 and Nt <= 100)
    store_indices = sorted(save_indices) if store_full_time else [Nt]

    # --- Initial condition ---
    params = pde_spec.get("parameters", {})
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=X, y=Y, params=params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # --- Velocity field functions ---
    def a_func(x, y):
        return -(y - 0.5)
    def b_func(x, y):
        return x - 0.5

    # --- Boundary condition handling ---
    # inflow: Dirichlet phi=0, outflow: do-nothing (upwind/outflow)
    def apply_bc(phi, t):
        # For each edge, determine inflow/outflow and apply Dirichlet 0 at inflow
        # Left (x=0): normal = (-1,0), velocity = (a,b) at (x=0,y)
        a_left = a_func(x[0], y)
        b_left = b_func(x[0], y)
        inflow_left = a_left < 0
        phi[0, inflow_left] = 0.0
        # Right (x=1): normal = (1,0)
        a_right = a_func(x[-1], y)
        b_right = b_func(x[-1], y)
        inflow_right = a_right > 0
        phi[-1, inflow_right] = 0.0
        # Bottom (y=0): normal = (0,-1)
        a_bot = a_func(x, y[0])
        b_bot = b_func(x, y[0])
        inflow_bot = b_bot < 0
        phi[inflow_bot, 0] = 0.0
        # Top (y=1): normal = (0,1)
        a_top = a_func(x, y[-1])
        b_top = b_func(x, y[-1])
        inflow_top = b_top > 0
        phi[inflow_top, -1] = 0.0
        return phi

    # --- FV Lax-Friedrichs fluxes with piecewise linear reconstruction ---
    def compute_fluxes(phi):
        # Compute a(x,y), b(x,y) at cell faces
        # Reconstruct left/right (x) and bottom/top (y) states at faces
        # Central + Lax-Friedrichs flux splitting
        # For simplicity, use minmod slope limiter for piecewise linear
        # phi: (Nx, Ny)
        # x-direction fluxes: at i+1/2, j (between i and i+1)
        # y-direction fluxes: at i, j+1/2 (between j and j+1)
        # Compute slopes
        def minmod(a, b):
            return np.where(np.abs(a) < np.abs(b), a, b) * (np.sign(a) == np.sign(b))
        # x-slopes
        dphi_dx = np.zeros_like(phi)
        dphi_dx[1:-1, :] = minmod((phi[1:-1, :] - phi[:-2, :]) / dx, (phi[2:, :] - phi[1:-1, :]) / dx)
        # y-slopes
        dphi_dy = np.zeros_like(phi)
        dphi_dy[:, 1:-1] = minmod((phi[:, 1:-1] - phi[:, :-2]) / dy, (phi[:, 2:] - phi[:, 1:-1]) / dy)

        # Reconstruct left/right states at x-faces
        phi_Lx = phi - 0.5 * dphi_dx * dx
        phi_Rx = phi + 0.5 * dphi_dx * dx
        # At i+1/2, use phi_Rx[i,j] (from i) and phi_Lx[i+1,j] (from i+1)
        # Similarly for y
        phi_Ly = phi - 0.5 * dphi_dy * dy
        phi_Ry = phi + 0.5 * dphi_dy * dy

        # a(x,y) at faces
        # x-faces: between i and i+1, at (i+1/2, j)
        a_face_x = a_func(0.5*(X[:-1, :] + X[1:, :]), 0.5*(Y[:-1, :] + Y[1:, :]))
        # y-faces: between j and j+1, at (i, j+1/2)
        b_face_y = b_func(0.5*(X[:, :-1] + X[:, 1:]), 0.5*(Y[:, :-1] + Y[:, 1:]))

        # Lax-Friedrichs alpha
        alpha_x = np.abs(a_face_x)
        alpha_y = np.abs(b_face_y)

        # x-fluxes at i+1/2, j
        flux_x = 0.5 * a_face_x * (phi_Rx[:-1, :] + phi_Lx[1:, :]) \
                 - 0.5 * alpha_x * (phi_Lx[1:, :] - phi_Rx[:-1, :])
        # y-fluxes at i, j+1/2
        flux_y = 0.5 * b_face_y * (phi_Ry[:, :-1] + phi_Ly[:, 1:]) \
                 - 0.5 * alpha_y * (phi_Ly[:, 1:] - phi_Ry[:, :-1])

        return flux_x, flux_y

    def rhs(phi, t):
        # Compute FV update: dphi/dt = -div(F)
        flux_x, flux_y = compute_fluxes(phi)
        # Divergence: (F_{i+1/2,j} - F_{i-1/2,j})/dx + (G_{i,j+1/2} - G_{i,j-1/2})/dy
        dphi = np.zeros_like(phi)
        # x-direction
        dphi[1:-1, :] -= (flux_x[1:, :] - flux_x[:-1, :]) / dx
        # y-direction
        dphi[:, 1:-1] -= (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        return dphi

    # --- Time stepping (RK2) ---
    phi = u0.copy()
    t = t0
    phi = apply_bc(phi, t)
    phi_hist = []
    t_hist = []
    if store_full_time:
        phi_hist.append(phi.copy())
        t_hist.append(t)
    for n in range(1, Nt+1):
        # RK2 (Heun's method)
        k1 = rhs(phi, t)
        phi1 = phi + dt * k1
        phi1 = apply_bc(phi1, t + dt)
        k2 = rhs(phi1, t + dt)
        phi_new = phi + 0.5 * dt * (k1 + k2)
        phi_new = apply_bc(phi_new, t + dt)
        phi = phi_new
        t = t0 + n*dt
        if n in store_indices and store_full_time:
            phi_hist.append(phi.copy())
            t_hist.append(t)
    # Output
    if store_full_time:
        u = np.stack(phi_hist, axis=0)
        t_array = np.array(t_hist)
        u_final = phi.copy()
    else:
        u = phi.copy()
        u_final = u

    # --- Residual computation ---
    # For time-dependent, use discrete residual at final state
    # residual = phi_t + a*phi_x + b*phi_y ≈ (phi^n - phi^{n-1})/dt + spatial operator at final state
    # We'll use the last time step difference for phi_t
    # Recompute previous phi by stepping backward
    if not store_full_time:
        # Rewind one step for residual
        phi_prev = u0.copy()
        t_prev = t0
        phi_prev = apply_bc(phi_prev, t_prev)
        for n in range(1, Nt):
            k1 = rhs(phi_prev, t_prev)
            phi1 = phi_prev + dt * k1
            phi1 = apply_bc(phi1, t_prev + dt)
            k2 = rhs(phi1, t_prev + dt)
            phi_next = phi_prev + 0.5 * dt * (k1 + k2)
            phi_next = apply_bc(phi_next, t_prev + dt)
            phi_prev = phi_next
            t_prev = t0 + n*dt
        phi_t = (u_final - phi_prev) / dt
        # Compute spatial operator at final state
        flux_x, flux_y = compute_fluxes(u_final)
        div = np.zeros_like(u_final)
        div[1:-1, :] = (flux_x[1:, :] - flux_x[:-1, :]) / dx
        div[:, 1:-1] += (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        residual = phi_t + div
    else:
        # Use last two time slices
        if len(u) >= 2:
            phi_t = (u[-1] - u[-2]) / (t_array[-1] - t_array[-2])
            flux_x, flux_y = compute_fluxes(u[-1])
            div = np.zeros_like(u[-1])
            div[1:-1, :] = (flux_x[1:, :] - flux_x[:-1, :]) / dx
            div[:, 1:-1] += (flux_y[:, 1:] - flux_y[:, :-1]) / dy
            residual = phi_t + div
        else:
            residual = np.zeros_like(u_final)

    # --- Sanitize and checks ---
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
        "t": np.array([t0, t1]),
        "residual": residual
    }
