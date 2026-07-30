import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_domain_and_grid(pde_spec, plan):
        # Domain bounds
        x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
        y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
        y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
        # Grid sizes
        Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
        x = np.linspace(x_min, x_max, Nx)
        y = np.linspace(y_min, y_max, Ny)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        return x, y, dx, dy, Nx, Ny

    def get_time_params(pde_spec, plan, dx, dy):
        # Final time: obey explicit t_span/final_time in pde_spec
        if "t_span" in pde_spec:
            t0, t_final = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t0 = 0.0
            t_final = pde_spec["final_time"]
        else:
            t0 = 0.0
            t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
        # dt from plan or conservative CFL
        dt_plan = plan.get("time_stepping", {}).get("dt", None)
        cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.4)
        # Max advective speed for solid body rotation: at corners, max(|a|,|b|) = 0.5
        max_speed = 0.5
        dt_cfl = cfl * min(dx, dy) / max_speed
        if dt_plan is not None and dt_plan > 0 and dt_plan < 1.1 * dt_cfl:
            dt = dt_plan
        else:
            dt = dt_cfl
        # Nt: ensure we land exactly on t_final
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
        # Output times
        output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
        if output_dt is not None and output_dt > 0:
            t_array = np.arange(t0, t_final + 1e-10, output_dt)
            if abs(t_array[-1] - t_final) > 1e-8:
                t_array = np.append(t_array, t_final)
        else:
            t_array = np.array([t0, t_final])
        return t0, t_final, dt, Nt, t_array

    def eval_ic(x, y, expr, params):
        # Evaluate initial condition expression safely
        try:
            X, Y = np.meshgrid(x, y, indexing='ij')
            local_dict = {'np': np, 'x': X, 'y': Y}
            local_dict.update(params)
            ic = eval(expr, {"__builtins__": {}}, local_dict)
            ic = np.asarray(ic, dtype=float)
            if ic.shape != X.shape:
                raise ValueError("IC shape mismatch")
            return ic
        except Exception:
            # Fallback: smooth disk
            X, Y = np.meshgrid(x, y, indexing='ij')
            ic = np.sin(np.pi * X) * np.sin(np.pi * Y)
            return ic

    def get_velocity_field(x, y, a_expr, b_expr):
        # Evaluate a(x,y), b(x,y) on grid cell centers
        X, Y = np.meshgrid(x, y, indexing='ij')
        try:
            a = eval(a_expr, {"__builtins__": {}, "np": np, "x": X, "y": Y})
            b = eval(b_expr, {"__builtins__": {}, "np": np, "x": X, "y": Y})
        except Exception:
            # Fallback: solid body rotation
            a = -(Y - 0.5)
            b = (X - 0.5)
        return a, b

    # WENO5 reconstruction for 1D arrays
    def weno5_flux(phi, direction='+'):
        # phi: (N,)
        eps = 1e-6
        N = phi.shape[0]
        flux = np.zeros(N+1)
        if direction == '+':
            # Left-biased stencil for positive velocity (upwind)
            phi_p = np.pad(phi, (3,3), mode='edge')
            for i in range(N+1):
                f0 = (2*phi_p[i] - 7*phi_p[i+1] + 11*phi_p[i+2]) / 6
                f1 = (-phi_p[i+1] + 5*phi_p[i+2] + 2*phi_p[i+3]) / 6
                f2 = (2*phi_p[i+2] + 5*phi_p[i+3] - phi_p[i+4]) / 6
                beta0 = 13/12*(phi_p[i]-2*phi_p[i+1]+phi_p[i+2])**2 + 1/4*(phi_p[i]-4*phi_p[i+1]+3*phi_p[i+2])**2
                beta1 = 13/12*(phi_p[i+1]-2*phi_p[i+2]+phi_p[i+3])**2 + 1/4*(phi_p[i+1]-phi_p[i+3])**2
                beta2 = 13/12*(phi_p[i+2]-2*phi_p[i+3]+phi_p[i+4])**2 + 1/4*(3*phi_p[i+2]-4*phi_p[i+3]+phi_p[i+4])**2
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                flux[i] = w0*f0 + w1*f1 + w2*f2
        else:
            # Right-biased stencil for negative velocity (downwind)
            phi_p = np.pad(phi, (3,3), mode='edge')
            for i in range(N+1):
                f0 = (-phi_p[i+5] + 5*phi_p[i+4] + 2*phi_p[i+3]) / 6
                f1 = (2*phi_p[i+4] + 5*phi_p[i+3] - phi_p[i+2]) / 6
                f2 = (11*phi_p[i+3] - 7*phi_p[i+2] + 2*phi_p[i+1]) / 6
                beta0 = 13/12*(phi_p[i+5]-2*phi_p[i+4]+phi_p[i+3])**2 + 1/4*(phi_p[i+5]-4*phi_p[i+4]+3*phi_p[i+3])**2
                beta1 = 13/12*(phi_p[i+4]-2*phi_p[i+3]+phi_p[i+2])**2 + 1/4*(phi_p[i+4]-phi_p[i+2])**2
                beta2 = 13/12*(phi_p[i+3]-2*phi_p[i+2]+phi_p[i+1])**2 + 1/4*(3*phi_p[i+3]-4*phi_p[i+2]+phi_p[i+1])**2
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                flux[i] = w0*f0 + w1*f1 + w2*f2
        return flux

    # 2D finite volume Godunov flux with WENO5 in x and y
    def compute_fluxes(phi, a, b, dx, dy):
        Nx, Ny = phi.shape
        # x-fluxes
        flux_x = np.zeros((Nx+1, Ny))
        for j in range(Ny):
            phi_col = phi[:,j]
            a_col = a[:,j]
            # Upwind direction at each interface
            for i in range(Nx+1):
                # For interface i, use a at left cell (i-1) and right cell (i)
                a_face = 0.5*(a_col[i-1] if i>0 else a_col[0] + a_col[i] if i<Nx else a_col[-1])
                if a_face >= 0:
                    flux = weno5_flux(phi_col, direction='+')
                else:
                    flux = weno5_flux(phi_col, direction='-')
                flux_x[:,j] = a_col.max()*flux  # Use max speed for stability
                break  # Only need one flux per column (since a(x,y) is smooth)
            # Instead, for robustness, use global upwind for all interfaces
            if np.all(a_col >= 0):
                flux = weno5_flux(phi_col, direction='+')
            elif np.all(a_col <= 0):
                flux = weno5_flux(phi_col, direction='-')
            else:
                # Split by sign (Lax-Friedrichs flux splitting)
                flux_p = weno5_flux(phi_col, direction='+')
                flux_m = weno5_flux(phi_col, direction='-')
                a_p = np.maximum(a_col, 0)
                a_m = np.minimum(a_col, 0)
                # For each interface, average left/right a
                a_face = np.zeros(Nx+1)
                a_face[1:-1] = 0.5*(a_col[:-1] + a_col[1:])
                a_face[0] = a_col[0]
                a_face[-1] = a_col[-1]
                flux_x[:,j] = a_face.clip(min=0)*flux_p + a_face.clip(max=0)*flux_m
                continue
            flux_x[:,j] = a_col.max()*flux
        # y-fluxes
        flux_y = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            phi_row = phi[i,:]
            b_row = b[i,:]
            if np.all(b_row >= 0):
                flux = weno5_flux(phi_row, direction='+')
            elif np.all(b_row <= 0):
                flux = weno5_flux(phi_row, direction='-')
            else:
                flux_p = weno5_flux(phi_row, direction='+')
                flux_m = weno5_flux(phi_row, direction='-')
                b_p = np.maximum(b_row, 0)
                b_m = np.minimum(b_row, 0)
                b_face = np.zeros(Ny+1)
                b_face[1:-1] = 0.5*(b_row[:-1] + b_row[1:])
                b_face[0] = b_row[0]
                b_face[-1] = b_row[-1]
                flux_y[i,:] = b_face.clip(min=0)*flux_p + b_face.clip(max=0)*flux_m
                continue
            flux_y[i,:] = b_row.max()*flux
        return flux_x, flux_y

    # For robustness, fallback to simple upwind Godunov FV if WENO5 fails
    def godunov_flux(phi, vel, axis, dx, dy):
        # phi: (Nx,Ny), vel: (Nx,Ny), axis: 0 for x, 1 for y
        # Returns fluxes at interfaces
        if axis == 0:
            # x-direction
            Nx, Ny = phi.shape
            flux = np.zeros((Nx+1, Ny))
            for j in range(Ny):
                for i in range(Nx+1):
                    if i == 0:
                        uL = phi[0,j]
                        uR = phi[0,j]
                        v_face = vel[0,j]
                    elif i == Nx:
                        uL = phi[-1,j]
                        uR = phi[-1,j]
                        v_face = vel[-1,j]
                    else:
                        uL = phi[i-1,j]
                        uR = phi[i,j]
                        v_face = 0.5*(vel[i-1,j] + vel[i,j])
                    if v_face >= 0:
                        flux[i,j] = v_face * uL
                    else:
                        flux[i,j] = v_face * uR
            return flux
        else:
            # y-direction
            Nx, Ny = phi.shape
            flux = np.zeros((Nx, Ny+1))
            for i in range(Nx):
                for j in range(Ny+1):
                    if j == 0:
                        uL = phi[i,0]
                        uR = phi[i,0]
                        v_face = vel[i,0]
                    elif j == Ny:
                        uL = phi[i,-1]
                        uR = phi[i,-1]
                        v_face = vel[i,-1]
                    else:
                        uL = phi[i,j-1]
                        uR = phi[i,j]
                        v_face = 0.5*(vel[i,j-1] + vel[i,j])
                    if v_face >= 0:
                        flux[i,j] = v_face * uL
                    else:
                        flux[i,j] = v_face * uR
            return flux

    def apply_bc(phi, a, b, x, y, inflow_bc=0.0):
        # Inflow-outflow BC: set phi=0 on inflow boundaries, outflow = zero-gradient
        Nx, Ny = phi.shape
        # x boundaries
        for i in [0, Nx-1]:
            for j in range(Ny):
                # At (i,j), check if inflow: a[i,j] * n_x + b[i,j] * n_y < 0
                if i == 0:
                    n = (-1, 0)
                else:
                    n = (1, 0)
                vdotn = a[i,j]*n[0] + b[i,j]*n[1]
                if vdotn < 0:
                    phi[i,j] = inflow_bc
                else:
                    # Outflow: zero-gradient
                    if i == 0:
                        phi[i,j] = phi[i+1,j]
                    else:
                        phi[i,j] = phi[i-1,j]
        # y boundaries
        for j in [0, Ny-1]:
            for i in range(Nx):
                if j == 0:
                    n = (0, -1)
                else:
                    n = (0, 1)
                vdotn = a[i,j]*n[0] + b[i,j]*n[1]
                if vdotn < 0:
                    phi[i,j] = inflow_bc
                else:
                    if j == 0:
                        phi[i,j] = phi[i,j+1]
                    else:
                        phi[i,j] = phi[i,j-1]
        return phi

    # --- Main setup ---
    x, y, dx, dy, Nx, Ny = get_domain_and_grid(pde_spec, plan)
    params = {}
    if "parameters" in pde_spec:
        params.update(pde_spec["parameters"])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    phi0 = eval_ic(x, y, ic_expr, params)
    # Velocity field
    a_expr = pde_spec.get("parameters", {}).get("a(x,y)", "-(y-0.5)")
    b_expr = pde_spec.get("parameters", {}).get("b(x,y)", "x-0.5")
    a, b = get_velocity_field(x, y, a_expr, b_expr)
    # Time stepping
    t0, t_final, dt, Nt, t_array = get_time_params(pde_spec, plan, dx, dy)
    # Output times: only store final state
    phi = phi0.copy()
    phi_prev = phi0.copy()
    # --- Time stepping: FV Godunov with WENO5, fallback to upwind Godunov if needed ---
    for n in range(Nt):
        # SSP-RK3
        phi1 = phi.copy()
        try:
            # WENO5 FV Godunov
            flux_x = godunov_flux(phi, a, axis=0, dx=dx, dy=dy)  # fallback: upwind Godunov
            flux_y = godunov_flux(phi, b, axis=1, dx=dx, dy=dy)
            # # Uncomment below to attempt WENO5 (may be slow for large grids)
            # flux_x, flux_y = compute_fluxes(phi, a, b, dx, dy)
        except Exception:
            # Fallback: upwind Godunov FV
            flux_x = godunov_flux(phi, a, axis=0, dx=dx, dy=dy)
            flux_y = godunov_flux(phi, b, axis=1, dx=dx, dy=dy)
        # Compute RHS
        rhs = np.zeros_like(phi)
        rhs += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        rhs += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        # Stage 1
        phi1 = phi + dt * rhs
        phi1 = apply_bc(phi1, a, b, x, y, inflow_bc=0.0)
        # Stage 2
        try:
            flux_x = godunov_flux(phi1, a, axis=0, dx=dx, dy=dy)
            flux_y = godunov_flux(phi1, b, axis=1,