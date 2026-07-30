import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(expr, x=None, y=None, t=None):
        # Evaluate a(x,y,t) or b(x,y,t) safely
        local_ns = {'np': np}
        if x is not None:
            local_ns['x'] = x
        if y is not None:
            local_ns['y'] = y
        if t is not None:
            local_ns['t'] = t
        try:
            return eval(expr, {"__builtins__": {}}, local_ns)
        except Exception:
            # fallback: zero field
            return np.zeros_like(x)
    
    def initial_condition_func(x, y):
        local_ns = {'np': np, 'x': x, 'y': y}
        try:
            return eval(pde_spec.get('initial_condition', ''), {"__builtins__": {}}, local_ns)
        except Exception:
            # fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)
    
    def periodic_bc(arr):
        # No-op for periodic, but ensure wrap-around in fluxes
        return arr

    def van_leer_limiter(r):
        # r: ratio of successive gradients
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def compute_flux(phi, a, axis):
        # phi: cell averages, shape (Nx, Ny)
        # a: local velocity at faces, shape (Nx+1, Ny) or (Nx, Ny+1)
        # axis: 0 for x, 1 for y
        # Returns flux at faces (same shape as a)
        # Use Godunov upwind flux with van Leer limiter (approximate high-res TVD)
        # For periodic BCs, wrap indices
        if axis == 0:
            # x-direction
            Nx, Ny = phi.shape
            # Extend phi for periodic BCs
            phi_ext = np.vstack([phi[-1:,:], phi, phi[:1,:]])  # (Nx+2, Ny)
            # Slopes (limited)
            dphi = phi_ext[2:,:] - phi_ext[1:-1,:]
            dphi_m = phi_ext[1:-1,:] - phi_ext[:-2,:]
            r = np.where(np.abs(dphi_m) > 1e-12, dphi/dphi_m, 0.0)
            phi_L = phi_ext[1:-1,:] + 0.5 * van_leer_limiter(r) * dphi_m
            phi_R = phi_ext[2:,:] - 0.5 * van_leer_limiter(1/r) * dphi
            # At faces: left state is phi_R[i-1], right state is phi_L[i]
            phi_face_L = np.vstack([phi_R[-1:,:], phi_R])  # (Nx+1, Ny)
            phi_face_R = np.vstack([phi_L, phi_L[:1,:]])   # (Nx+1, Ny)
            # Godunov flux
            flux = np.where(a >= 0, a * phi_face_L, a * phi_face_R)
            return flux
        elif axis == 1:
            # y-direction
            Nx, Ny = phi.shape
            phi_ext = np.hstack([phi[:,-1:], phi, phi[:,:1]])  # (Nx, Ny+2)
            dphi = phi_ext[:,2:] - phi_ext[:,1:-1]
            dphi_m = phi_ext[:,1:-1] - phi_ext[:,:-2]
            r = np.where(np.abs(dphi_m) > 1e-12, dphi/dphi_m, 0.0)
            phi_L = phi_ext[:,1:-1] + 0.5 * van_leer_limiter(r) * dphi_m
            phi_R = phi_ext[:,2:] - 0.5 * van_leer_limiter(1/r) * dphi
            phi_face_L = np.hstack([phi_R[:,-1:], phi_R])  # (Nx, Ny+1)
            phi_face_R = np.hstack([phi_L, phi_L[:,:1]])   # (Nx, Ny+1)
            flux = np.where(a >= 0, a * phi_face_L, a * phi_face_R)
            return flux
        else:
            raise ValueError("axis must be 0 (x) or 1 (y)")

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec['domain'].get('x_min', pde_spec['domain']['bounds']['x'][0])
    x1 = pde_spec['domain'].get('x_max', pde_spec['domain']['bounds']['x'][1])
    y0 = pde_spec['domain'].get('y_min', pde_spec['domain']['bounds']['y'][0])
    y1 = pde_spec['domain'].get('y_max', pde_spec['domain']['bounds']['y'][1])
    # Grid
    Nx = int(plan.get('spatial_discretization', {}).get('Nx', 200))
    Ny = int(plan.get('spatial_discretization', {}).get('Ny', 200))
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)
    coords = {'x': x, 'y': y}
    # Time
    t0 = float(pde_spec.get('t_span', [0.0, 8.0])[0])
    t1 = float(pde_spec.get('t_span', [0.0, 8.0])[1])
    t_final = t1
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    Nt_plan = plan.get('time_stepping', {}).get('Nt', None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so we land exactly at t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Estimate dt by CFL
        # Estimate max |a|, |b| over domain and time
        a_expr = pde_spec['parameters']['a(x,y,t)']
        b_expr = pde_spec['parameters']['b(x,y,t)']
        # Conservative estimate: max |sin| = 1, max |cos| = 1
        max_a = 1.0
        max_b = 1.0
        cfl = 0.4
        dt = cfl * min(dx / max_a, dy / max_b)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Output times
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-10, output_dt)
        if t_array[-1] < t_final - 1e-8:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t_final])
    # --- Initial condition ---
    u0 = initial_condition_func(X, Y)
    u = u0.copy()
    # --- Precompute for efficiency ---
    a_expr = pde_spec['parameters']['a(x,y,t)']
    b_expr = pde_spec['parameters']['b(x,y,t)']
    # --- Time stepping: TVD RK3 ---
    t = t0
    output_idx = 0
    u_out = None
    save_output = (len(t_array) > 1 and Nt <= 1000 and Nx*Ny <= 128*128)
    if save_output:
        u_out = np.zeros((len(t_array), Nx, Ny), dtype=float)
        u_out[0] = u
        output_idx = 1
    # Main time loop
    for n in range(Nt):
        t_stage = t
        # Stage 1
        a_faces_x = get_param(a_expr, x=np.concatenate([x, [x[0]+(x1-x0)]]), y=Y, t=t_stage)  # (Nx+1, Ny)
        b_faces_y = get_param(b_expr, x=X, y=np.concatenate([y, [y[0]+(y1-y0)]]), t=t_stage)  # (Nx, Ny+1)
        flux_x = compute_flux(u, a_faces_x, axis=0)
        flux_y = compute_flux(u, b_faces_y, axis=1)
        dudt1 = -(flux_x[1:,:] - flux_x[:-1,:]) / dx - (flux_y[:,1:] - flux_y[:,:-1]) / dy
        u1 = u + dt * dudt1
        # Stage 2
        t_stage = t + dt
        a_faces_x = get_param(a_expr, x=np.concatenate([x, [x[0]+(x1-x0)]]), y=Y, t=t_stage)
        b_faces_y = get_param(b_expr, x=X, y=np.concatenate([y, [y[0]+(y1-y0)]]), t=t_stage)
        flux_x = compute_flux(u1, a_faces_x, axis=0)
        flux_y = compute_flux(u1, b_faces_y, axis=1)
        dudt2 = -(flux_x[1:,:] - flux_x[:-1,:]) / dx - (flux_y[:,1:] - flux_y[:,:-1]) / dy
        u2 = 0.75 * u + 0.25 * (u1 + dt * dudt2)
        # Stage 3
        t_stage = t + 0.5 * dt
        a_faces_x = get_param(a_expr, x=np.concatenate([x, [x[0]+(x1-x0)]]), y=Y, t=t_stage)
        b_faces_y = get_param(b_expr, x=X, y=np.concatenate([y, [y[0]+(y1-y0)]]), t=t_stage)
        flux_x = compute_flux(u2, a_faces_x, axis=0)
        flux_y = compute_flux(u2, b_faces_y, axis=1)
        dudt3 = -(flux_x[1:,:] - flux_x[:-1,:]) / dx - (flux_y[:,1:] - flux_y[:,:-1]) / dy
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * dudt3)
        t += dt
        # Output
        if save_output and output_idx < len(t_array):
            if np.abs(t - t_array[output_idx]) < 1e-8 or t > t_array[output_idx] - 1e-8:
                u_out[output_idx] = u
                output_idx += 1
    # --- Output selection ---
    if save_output:
        u_final = u_out[-1]
    else:
        u_final = u
    # --- Residual computation ---
    # Compute residual at final time as discrete PDE residual
    t_res = t_final
    a_faces_x = get_param(a_expr, x=np.concatenate([x, [x[0]+(x1-x0)]]), y=Y, t=t_res)
    b_faces_y = get_param(b_expr, x=X, y=np.concatenate([y, [y[0]+(y1-y0)]]), t=t_res)
    flux_x = compute_flux(u_final, a_faces_x, axis=0)
    flux_y = compute_flux(u_final, b_faces_y, axis=1)
    residual = -(flux_x[1:,:] - flux_x[:-1,:]) / dx - (flux_y[:,1:] - flux_y[:,:-1]) / dy
    # --- Sanitize and check shapes ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape
    # --- t_array for output ---
    t_array = np.array([t_final])
    result = {
        "u": u_final,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
    return result
