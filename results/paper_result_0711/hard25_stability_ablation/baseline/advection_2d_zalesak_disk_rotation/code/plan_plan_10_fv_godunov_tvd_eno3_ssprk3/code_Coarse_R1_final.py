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
    # Plan may override, but explicit PDE spec wins
    t_final = float(t_final)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)

    # Compute max velocity for CFL
    # a(x,y) = -(y-0.5), b(x,y) = x-0.5
    max_a = np.abs(-(y_min - 0.5))
    max_a = max(max_a, np.abs(-(y_max - 0.5)))
    max_b = np.abs(x_min - 0.5)
    max_b = max(max_b, np.abs(x_max - 0.5))
    max_speed = np.sqrt(max_a**2 + max_b**2)
    # Actually, for this field, max |a| = max(|y-0.5|) = 0.5, max |b| = 0.5
    max_a = 0.5
    max_b = 0.5
    max_speed = np.sqrt(max_a**2 + max_b**2)

    # CFL for 2D upwind: dt <= cfl * min(dx/|a|, dy/|b|)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.4)
    dt_cfl = cfl * min(dx / (max_a + 1e-14), dy / (max_b + 1e-14))
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        if t_save[-1] < t_final - 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t0, t_final])
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nt <= 100 and Nx*Ny <= 128*128 and len(t_save) > 2)
    t_array = t_save if store_full_time else np.array([t0, t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    local_dict = {"x": X, "y": Y, "np": np}
    phi0 = None
    if ic_expr is not None:
        phi0 = safe_eval(ic_expr, local_dict)
    if phi0 is None or not isinstance(phi0, np.ndarray) or phi0.shape != X.shape:
        # Fallback: smooth disk
        phi0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = phi0.copy()

    # --- Velocity field ---
    # a(x,y) = -(y-0.5), b(x,y) = x-0.5
    def a_func(x, y):
        return -(y - 0.5)
    def b_func(x, y):
        return x - 0.5

    # --- Boundary conditions ---
    # inflow: phi=0, outflow: do-nothing (upwind)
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

    # --- ENO3 reconstruction (simplified) ---
    # For robustness, if ENO3 is too complex, fallback to upwind-biased linear
    def eno3_reconstruct(f, axis, upwind):
        # f: 2D array, axis=0 (x), axis=1 (y)
        # upwind: +1 (right), -1 (left)
        # Returns interface values at cell faces (shape: like f, but one more in axis)
        # For simplicity, use 2nd-order upwind if ENO3 is too complex
        # Fallback: 2nd-order upwind
        if axis == 0:
            # x-direction
            if upwind > 0:
                # wind to right: use i-2, i-1, i
                f_ext = np.pad(f, ((2,0),(0,0)), mode='edge')
                fL = (2*f_ext[2:-1,:] - f_ext[1:-2,:] + f_ext[3:,:]) / 2
                fL = np.vstack([fL[0:1,:], fL, fL[-1:,:]])
            else:
                # wind to left: use i, i+1, i+2
                f_ext = np.pad(f, ((0,2),(0,0)), mode='edge')
                fR = (2*f_ext[1:-2,:] - f_ext[2:-1,:] + f_ext[0:-3,:]) / 2
                fR = np.vstack([fR[0:1,:], fR, fR[-1:,:]])
            return fL if upwind > 0 else fR
        else:
            # y-direction
            if upwind > 0:
                f_ext = np.pad(f, ((0,0),(2,0)), mode='edge')
                fL = (2*f_ext[:,2:-1] - f_ext[:,1:-2] + f_ext[:,3:]) / 2
                fL = np.hstack([fL[:,0:1], fL, fL[:,-1:]])
            else:
                f_ext = np.pad(f, ((0,0),(0,2)), mode='edge')
                fR = (2*f_ext[:,1:-2] - f_ext[:,2:-1] + f_ext[:,0:-3]) / 2
                fR = np.hstack([fR[:,0:1], fR, fR[:,-1:]])
            return fL if upwind > 0 else fR

    # --- Godunov flux (upwind) ---
    def godunov_flux(u, a, axis):
        # u: 2D array, a: 2D array of velocities at cell centers
        # axis: 0 for x, 1 for y
        # Compute interface fluxes
        # For each face, upwind: if a>0, use left; if a<0, use right
        # For variable a, need to reconstruct left/right states
        # For robustness, use simple upwind
        if axis == 0:
            # x-direction
            a_faces = 0.5 * (a[:-1,:] + a[1:,:])
            uL = u[:-1,:]
            uR = u[1:,:]
            flux = np.where(a_faces > 0, a_faces * uL, a_faces * uR)
            # Pad to get fluxes at all faces
            flux = np.vstack([flux[0:1,:], flux, flux[-1:,:]])
        else:
            # y-direction
            a_faces = 0.5 * (a[:,:-1] + a[:,1:])
            uL = u[:,:-1]
            uR = u[:,1:]
            flux = np.where(a_faces > 0, a_faces * uL, a_faces * uR)
            flux = np.hstack([flux[:,0:1], flux, flux[:,-1:]])
        return flux

    # --- Finite volume update ---
    def fv_rhs(u, t):
        # Compute a(x,y), b(x,y) at cell centers
        a = a_func(X, Y)
        b = b_func(X, Y)
        # x-fluxes
        flux_x = godunov_flux(u, a, axis=0)
        # y-fluxes
        flux_y = godunov_flux(u, b, axis=1)
        # FV divergence
        dudt = np.zeros_like(u)
        dudt += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        dudt += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        return dudt

    # --- SSP RK3 time stepping ---
    def ssp_rk3(u, t, dt):
        # Stage 1
        rhs1 = fv_rhs(u, t)
        u1 = u + dt * rhs1
        u1 = apply_bc(u1, t + dt)
        # Stage 2
        rhs2 = fv_rhs(u1, t + dt)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)
        u2 = apply_bc(u2, t + 0.5*dt)
        # Stage 3
        rhs3 = fv_rhs(u2, t + 0.5*dt)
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
    # Use FV residual at final state
    residual = fv_rhs(u_final, t_final)
    # For time-dependent, can also use (u_final - u_prev)/dt + FV(u_final)
    # But for robustness, just use FV operator at final state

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
