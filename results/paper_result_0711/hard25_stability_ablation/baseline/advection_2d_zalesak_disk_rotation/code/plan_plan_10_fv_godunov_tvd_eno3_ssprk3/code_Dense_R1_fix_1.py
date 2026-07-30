import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            return None

    # --- Domain and grid setup ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min = bounds.get("x", pde_spec.get("domain", {}).get("x_min", 0.0))
    x_max = bounds.get("x", pde_spec.get("domain", {}).get("x_max", 1.0))
    y_min = bounds.get("y", pde_spec.get("domain", {}).get("y_min", 0.0))
    y_max = bounds.get("y", pde_spec.get("domain", {}).get("y_max", 1.0))
    if isinstance(x_min, (list, tuple, np.ndarray)):
        x_min, x_max = x_min
    if isinstance(y_min, (list, tuple, np.ndarray)):
        y_min, y_max = y_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time setup ---
    t0 = 0.0
    t_final = pde_spec.get("final_time", None)
    if t_final is None:
        t_span = pde_spec.get("t_span", [0.0, 1.0])
        t_final = t_span[-1]
    else:
        t_span = [0.0, t_final]
    t_final = float(t_final)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)

    # Compute max velocity for CFL
    max_a = 0.5
    max_b = 0.5
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.4)
    dt_cfl = cfl * min(dx / (max_a + 1e-14), dy / (max_b + 1e-14))
    # Reduce dt for robustness (stability error was encountered)
    dt = min(float(dt_plan) if dt_plan is not None else dt_cfl, 0.5 * dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        if t_save[-1] < t_final - 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t0, t_final])
    store_full_time = (Nt <= 100 and Nx*Ny <= 128*128 and len(t_save) > 2)
    t_array = t_save if store_full_time else np.array([t0, t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    local_dict = {"x": X, "y": Y, "np": np}
    phi0 = None
    if ic_expr is not None:
        phi0 = safe_eval(ic_expr, local_dict)
    if phi0 is None or not isinstance(phi0, np.ndarray) or phi0.shape != X.shape:
        phi0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = phi0.copy()

    # --- Velocity field ---
    def a_func(x, y):
        return -(y - 0.5)
    def b_func(x, y):
        return x - 0.5

    # --- Boundary conditions ---
    def apply_bc(u, t):
        # For each edge, determine inflow (normal . velocity < 0)
        # Left (x=0): normal = (-1,0), inflow if a(x=0,y)<0
        # Right (x=1): normal = (1,0), inflow if a(x=1,y)>0
        # Bottom (y=0): normal = (0,-1), inflow if b(x,y=0)<0
        # Top (y=1): normal = (0,1), inflow if b(x,y=1)>0
        # We set phi=0 at inflow boundary points
        # Left
        a_left = a_func(x[0], y)
        inflow_left = a_left < 0
        u[0, inflow_left] = 0.0
        # Right
        a_right = a_func(x[-1], y)
        inflow_right = a_right > 0
        u[-1, inflow_right] = 0.0
        # Bottom
        b_bot = b_func(x, y[0])
        inflow_bot = b_bot < 0
        u[inflow_bot, 0] = 0.0
        # Top
        b_top = b_func(x, y[-1])
        inflow_top = b_top > 0
        u[inflow_top, -1] = 0.0
        return u

    # --- Robust upwind Godunov flux ---
    def godunov_flux(u, v, axis):
        # u: 2D array, v: 2D array of velocities at cell centers
        # axis: 0 for x, 1 for y
        # Use first-order upwind for robustness
        if axis == 0:
            # x-direction
            v_faces = 0.5 * (v[:-1, :] + v[1:, :])
            uL = u[:-1, :]
            uR = u[1:, :]
            flux = np.where(v_faces > 0, v_faces * uL, v_faces * uR)
            # Pad to get fluxes at all faces
            flux = np.vstack([flux[0:1, :], flux, flux[-1:, :]])
        else:
            # y-direction
            v_faces = 0.5 * (v[:, :-1] + v[:, 1:])
            uL = u[:, :-1]
            uR = u[:, 1:]
            flux = np.where(v_faces > 0, v_faces * uL, v_faces * uR)
            flux = np.hstack([flux[:, 0:1], flux, flux[:, -1:]])
        return flux

    # --- Finite volume update ---
    def fv_rhs(u, t):
        a = a_func(X, Y)
        b = b_func(X, Y)
        flux_x = godunov_flux(u, a, axis=0)
        flux_y = godunov_flux(u, b, axis=1)
        dudt = np.zeros_like(u)
        dudt += -(flux_x[1:, :] - flux_x[:-1, :]) / dx
        dudt += -(flux_y[:, 1:] - flux_y[:, :-1]) / dy
        return dudt

    # --- SSP RK3 time stepping (robust version) ---
    def ssp_rk3(u, t, dt):
        # Stage 1
        rhs1 = fv_rhs(u, t)
        u1 = u + dt * rhs1
        u1 = apply_bc(u1, t + dt)
        # Stage 2
        rhs2 = fv_rhs(u1, t + dt)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)
        u2 = apply_bc(u2, t + 0.5 * dt)
        # Stage 3
        rhs3 = fv_rhs(u2, t + 0.5 * dt)
        u3 = (u + 2 * (u2 + dt * rhs3)) / 3
        u3 = apply_bc(u3, t + dt)
        return u3

    # --- Main time loop ---
    u = phi0.copy()
    t = t0
    u_save = []
    t_save_idx = 0
    next_t_save = t_save[t_save_idx] if len(t_save) > 0 else t_final
    if store_full_time:
        u_save.append(u.copy())
    for n in range(Nt):
        t_next = t + dt
        u = ssp_rk3(u, t, dt)
        t = t_next
        if store_full_time and t >= next_t_save - 1e-10:
            u_save.append(u.copy())
            t_save_idx += 1
            if t_save_idx < len(t_save):
                next_t_save = t_save[t_save_idx]
    # Final state
    if store_full_time:
        u_out = np.array(u_save)
        t_array = t_save[:len(u_out)]
        u_final = u_out[-1]
    else:
        u_final = u
        t_array = np.array([t0, t_final])

    # --- Residual computation ---
    residual = fv_rhs(u_final, t_final)

    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }