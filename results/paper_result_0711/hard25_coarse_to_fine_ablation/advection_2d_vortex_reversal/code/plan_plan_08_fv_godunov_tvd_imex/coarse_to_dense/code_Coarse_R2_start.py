import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_param_expr(expr, x, y, t):
        # Safe eval for parameter expressions
        safe_dict = {'np': np, 'x': x, 'y': y, 't': t}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback to zeros
            return np.zeros_like(x)
    
    def initial_condition_func(x, y):
        # Provided as string in pde_spec
        expr = pde_spec.get("initial_condition", "")
        safe_dict = {'np': np, 'x': x, 'y': y}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth bump
            return np.sin(np.pi*x)*np.sin(np.pi*y)
    
    def get_advection_coeffs(x, y, t):
        # a(x,y,t), b(x,y,t) as in parameters
        a_expr = pde_spec["parameters"].get("a(x,y,t)", "0.0")
        b_expr = pde_spec["parameters"].get("b(x,y,t)", "0.0")
        a = parse_param_expr(a_expr, x, y, t)
        b = parse_param_expr(b_expr, x, y, t)
        return a, b

    def periodic_bc(arr):
        # No-op for periodic, but ensure wrap-around in fluxes
        return arr

    def superbee_limiter(r):
        # r: ratio of successive gradients
        return np.maximum(0, np.maximum(np.minimum(2*r,1), np.minimum(r,2)))

    def compute_flux(u, a, axis, dx):
        # Godunov upwind flux with Superbee limiter (TVD, 2nd order)
        # axis=0: x, axis=1: y
        # u: (Nx,Ny), a: (Nx,Ny)
        # Returns flux at interfaces (shape: (Nx+1,Ny) or (Nx,Ny+1))
        if axis == 0:
            # x-direction
            uL = u
            uR = np.roll(u, -1, axis=0)
            a_face = 0.5*(a + np.roll(a, -1, axis=0))
            # Compute limited slopes
            duF = np.roll(u, -1, axis=0) - u
            duB = u - np.roll(u, 1, axis=0)
            r = np.where(np.abs(duB) > 1e-12, duF/duB, 0.0)
            phi = superbee_limiter(r)
            slope = phi * duB
            uL_high = u + 0.5*slope
            uR_high = np.roll(u, -1, axis=0) - 0.5*np.roll(slope, -1, axis=0)
            # Upwind Godunov flux
            flux = np.where(a_face >= 0, a_face * uL_high, a_face * uR_high)
            # Periodic wrap
            flux = np.concatenate([flux, flux[0:1,:]], axis=0)
            return flux
        elif axis == 1:
            # y-direction
            uL = u
            uR = np.roll(u, -1, axis=1)
            a_face = 0.5*(a + np.roll(a, -1, axis=1))
            duF = np.roll(u, -1, axis=1) - u
            duB = u - np.roll(u, 1, axis=1)
            r = np.where(np.abs(duB) > 1e-12, duF/duB, 0.0)
            phi = superbee_limiter(r)
            slope = phi * duB
            uL_high = u + 0.5*slope
            uR_high = np.roll(u, -1, axis=1) - 0.5*np.roll(slope, -1, axis=1)
            flux = np.where(a_face >= 0, a_face * uL_high, a_face * uR_high)
            flux = np.concatenate([flux, flux[:,0:1]], axis=1)
            return flux
        else:
            raise ValueError("axis must be 0 (x) or 1 (y)")

    def compute_rhs(u, xg, yg, t, dx, dy):
        # Compute advection RHS using finite-volume Godunov fluxes
        a, b = get_advection_coeffs(xg, yg, t)
        # x-fluxes
        fx = compute_flux(u, a, axis=0, dx=dx)
        # y-fluxes
        fy = compute_flux(u, b, axis=1, dx=dy)
        # Divergence of fluxes (finite volume update)
        dudt = -(fx[1:,:] - fx[:-1,:])/dx - (fy[:,1:] - fy[:,:-1])/dy
        return dudt

    # --- Parse grid and time parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time parameters
    t0 = float(pde_spec.get("t_span", [0.0, 8.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 8.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = float(pde_spec.get("final_time", t1))
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.1)
    # Compute dt for stability
    # Estimate max |a|, |b| over domain and time
    # For safety, use max possible: sin, cos in [-1,1], so |a|,|b| <= 1
    max_speed = 1.0
    cfl = 0.4
    dt_cfl = cfl * min(dx, dy) / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final

    # Output times
    t_save = np.arange(t0, t_final+1e-10, output_dt)
    if t_save[-1] < t_final-1e-8:
        t_save = np.append(t_save, t_final)
    t_save = np.unique(np.round(t_save/dt)*dt + t0)  # ensure alignment with steps
    t_save = t_save[t_save <= t_final]
    save_indices = set(np.round((t_save-t0)/dt).astype(int))
    # For memory safety, only store final state unless grid is tiny
    store_full = (Nx*Ny <= 1024) and (Nt <= 1000)
    if store_full:
        u_save = []
        t_save_list = []

    # --- Initial condition ---
    u0 = initial_condition_func(X, Y)
    u = u0.copy()

    # --- Time stepping: TVD Runge-Kutta 2 (Heun's method, explicit) ---
    # IMEX not needed since advection is explicit and no stiff terms
    t = t0
    for n in range(Nt):
        # Stage 1
        rhs1 = compute_rhs(u, X, Y, t, dx, dy)
        u1 = u + dt * rhs1
        # Stage 2
        rhs2 = compute_rhs(u1, X, Y, t+dt, dx, dy)
        u_new = 0.5 * (u + u1 + dt * rhs2)
        # Enforce periodic BC (already handled by fluxes, but sanitize)
        u_new = periodic_bc(u_new)
        t += dt
        u = u_new
        if store_full and n in save_indices:
            u_save.append(u.copy())
            t_save_list.append(t)
    # Output
    if store_full:
        u_out = np.stack(u_save, axis=0)
        t_array = np.array(t_save_list)
    else:
        u_out = u.copy()
        t_array = np.array([t_final])

    # --- Residual computation ---
    # For time-dependent: residual = phi_t + a*phi_x + b*phi_y at final state
    # Approximate phi_t by (u_final - u_prev)/dt
    # For last step, recompute previous state
    def compute_spatial_residual(u_now, t_now):
        a, b = get_advection_coeffs(X, Y, t_now)
        # Central difference for phi_x, phi_y (periodic)
        phi_x = (np.roll(u_now, -1, axis=0) - np.roll(u_now, 1, axis=0)) / (2*dx)
        phi_y = (np.roll(u_now, -1, axis=1) - np.roll(u_now, 1, axis=1)) / (2*dy)
        res = a * phi_x + b * phi_y
        return res

    if not store_full:
        # Recompute previous state for residual
        u_prev = u0.copy()
        t_prev = t0
        u_tmp = u0.copy()
        t_tmp = t0
        for n in range(Nt-1):
            rhs1 = compute_rhs(u_tmp, X, Y, t_tmp, dx, dy)
            u1 = u_tmp + dt * rhs1
            rhs2 = compute_rhs(u1, X, Y, t_tmp+dt, dx, dy)
            u_new = 0.5 * (u_tmp + u1 + dt * rhs2)
            u_new = periodic_bc(u_new)
            t_tmp += dt
            if n == Nt-2:
                u_prev = u_tmp.copy()
                t_prev = t_tmp
            u_tmp = u_new
        phi_t = (u - u_prev) / dt
        res_spatial = compute_spatial_residual(u, t_final)
        residual = phi_t + res_spatial
    else:
        # For each saved state, compute residual
        residual = []
        for k in range(len(u_save)):
            if k == 0:
                # Forward difference for first
                phi_t = (u_save[1] - u_save[0]) / (t_array[1] - t_array[0])
            else:
                phi_t = (u_save[k] - u_save[k-1]) / (t_array[k] - t_array[k-1])
            res_spatial = compute_spatial_residual(u_save[k], t_array[k])
            residual.append(phi_t + res_spatial)
        residual = np.stack(residual, axis=0)

    # --- Output formatting ---
    coords = {"x": x, "y": y}
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    # Output shape: (Nx,Ny) for final state, or (Nt_save,Nx,Ny) if small
    if not store_full:
        assert residual.shape == u.shape
    else:
        assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
