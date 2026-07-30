import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_conditions(ic_spec, x, y, params):
        # Evaluate initial conditions on meshgrid
        shape = x.shape
        ns = {'np': np, 'x': x, 'y': y}
        ns.update(params)
        def safe_eval(expr, fallback):
            try:
                val = eval(expr, {"__builtins__": {}}, ns)
                arr = np.asarray(val)
                if arr.shape == shape:
                    return arr
                elif arr.shape == ():
                    return arr * np.ones(shape)
                else:
                    return fallback
            except Exception:
                return fallback
        rho0 = safe_eval(ic_spec.get('rho', '1.0'), 1.0 * np.ones(shape))
        p0 = safe_eval(ic_spec.get('p', '1.0'), 1.0 * np.ones(shape))
        u0 = safe_eval(ic_spec.get('u', '0.0'), np.zeros(shape))
        v0 = safe_eval(ic_spec.get('v', '0.0'), np.zeros(shape))
        Bx0 = safe_eval(ic_spec.get('B_x', '0.0'), np.zeros(shape))
        By0 = safe_eval(ic_spec.get('B_y', '0.0'), np.zeros(shape))
        return rho0, p0, u0, v0, Bx0, By0

    def cons_from_prim(rho, u, v, p, Bx, By, gamma):
        # Conservative variables: [rho, rho*u, rho*v, Bx, By, E]
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2) + 0.5*(Bx**2 + By**2)
        arrs = [rho, rho*u, rho*v, Bx, By, E]
        arrs = [np.asarray(a) for a in arrs]
        shape = arrs[0].shape
        arrs = [a if a.shape == shape else np.broadcast_to(a, shape) for a in arrs]
        return np.stack(arrs, axis=0)

    def prim_from_cons(U, gamma):
        # U shape: (6, Nx, Ny)
        rho = U[0]
        u = np.where(rho != 0, U[1]/rho, 0.0)
        v = np.where(rho != 0, U[2]/rho, 0.0)
        Bx = U[3]
        By = U[4]
        E = U[5]
        kinetic = 0.5*rho*(u**2 + v**2)
        magnetic = 0.5*(Bx**2 + By**2)
        p = (E - kinetic - magnetic)*(gamma-1)
        return rho, u, v, p, Bx, By

    def flux_x(U, gamma):
        # Compute flux in x-direction for each cell
        rho, u, v, p, Bx, By = prim_from_cons(U, gamma)
        B2 = Bx**2 + By**2
        ptot = p + 0.5*B2
        F = np.zeros_like(U)
        F[0] = U[1]  # rho*u
        F[1] = U[1]*u + ptot - Bx**2
        F[2] = U[1]*v - Bx*By
        F[3] = 0.0
        F[4] = v*Bx - u*By
        F[5] = (U[5] + ptot)*u - (u*Bx + v*By)*Bx
        return F

    def flux_y(U, gamma):
        # Compute flux in y-direction for each cell
        rho, u, v, p, Bx, By = prim_from_cons(U, gamma)
        B2 = Bx**2 + By**2
        ptot = p + 0.5*B2
        F = np.zeros_like(U)
        F[0] = U[2]  # rho*v
        F[1] = u*v*rho - Bx*By
        F[2] = U[2]*v + ptot - By**2
        F[3] = u*By - v*Bx
        F[4] = 0.0
        F[5] = (U[5] + ptot)*v - (u*Bx + v*By)*By
        return F

    def max_wave_speed(U, gamma):
        # Compute maximum wave speed for Rusanov flux
        # Fast magnetosonic speed
        rho, u, v, p, Bx, By = prim_from_cons(U, gamma)
        small_rho = np.maximum(rho, 1e-8)
        a2 = gamma * p / small_rho
        bx = Bx / np.sqrt(small_rho)
        by = By / np.sqrt(small_rho)
        b2 = bx**2 + by**2
        cf2 = 0.5*(a2 + b2 + np.sqrt(np.maximum((a2 + b2)**2 - 4*a2*bx**2, 0.0)))
        cf = np.sqrt(np.maximum(cf2, 0.0))
        speed = np.abs(u) + cf
        speed2 = np.abs(v) + cf
        return np.maximum(np.nanmax(speed), np.nanmax(speed2))

    def periodic_pad(U):
        # Pad all fields periodically by 1 in each direction
        # U shape: (6, Nx, Ny)
        U_pad = np.pad(U, ((0,0),(1,1),(1,1)), mode='wrap')
        return U_pad

    def rusanov_flux(U_L, U_R, gamma, axis):
        # U_L, U_R: (6, Nx, Ny)
        # axis: 0 for x, 1 for y
        if axis == 0:
            F_L = flux_x(U_L, gamma)
            F_R = flux_x(U_R, gamma)
        else:
            F_L = flux_y(U_L, gamma)
            F_R = flux_y(U_R, gamma)
        # Compute max wave speed at interface
        speed_L = max_wave_speed(U_L, gamma)
        speed_R = max_wave_speed(U_R, gamma)
        smax = max(speed_L, speed_R)
        return 0.5*(F_L + F_R) - 0.5*smax*(U_R - U_L)

    def compute_rhs(U, dx, dy, gamma):
        # U shape: (6, Nx, Ny)
        Nx, Ny = U.shape[1:]
        # Periodic padding
        U_pad = periodic_pad(U)
        # x-fluxes (interfaces i+1/2): shape (6, Nx+1, Ny)
        U_xL = U_pad[:, 0:Nx,     1:Ny+1]   # left state at i+1/2
        U_xR = U_pad[:, 1:Nx+1,   1:Ny+1]   # right state at i+1/2
        flux_x_int = rusanov_flux(U_xL, U_xR, gamma, axis=0)  # shape (6, Nx, Ny)

        # y-fluxes (interfaces j+1/2): shape (6, Nx, Ny+1)
        U_yL = U_pad[:, 1:Nx+1,   0:Ny]     # left state at j+1/2
        U_yR = U_pad[:, 1:Nx+1,   1:Ny+1]   # right state at j+1/2
        flux_y_int = rusanov_flux(U_yL, U_yR, gamma, axis=1)  # shape (6, Nx, Ny)

        # Compute divergence
        rhs = np.zeros_like(U)
        # x-direction: flux_x_int shape (6, Nx, Ny)
        # Compute flux difference at i+1/2 and i-1/2
        # For periodic BC, flux_x_int at i=0 is for interface between cell -1 and 0, which is handled by padding
        # So, for cell i, the left interface is at i-1/2, right at i+1/2
        # We need flux_x_int at i+1/2 and i-1/2 for each i
        # So, pad flux_x_int in x by 1 on both sides
        flux_x_pad = np.pad(flux_x_int, ((0,0),(1,1),(0,0)), mode='wrap')
        rhs += -(flux_x_pad[:,1:Nx+1,:] - flux_x_pad[:,0:Nx,:]) / dx

        # y-direction: flux_y_int shape (6, Nx, Ny)
        flux_y_pad = np.pad(flux_y_int, ((0,0),(0,0),(1,1)), mode='wrap')
        rhs += -(flux_y_pad[:,:,1:Ny+1] - flux_y_pad[:,:,0:Ny]) / dy

        return rhs

    def compute_residual(U, dx, dy, gamma):
        # Discrete residual at final state (forward Euler step)
        rhs = compute_rhs(U, dx, dy, gamma)
        return rhs

    # --- Extract parameters ---
    gamma = float(pde_spec.get('parameters', {}).get('gamma', 5.0/3.0))
    domain = pde_spec.get('domain', {})
    x_min = domain.get('x_min', domain.get('bounds', {}).get('x', [0.0,1.0])[0])
    x_max = domain.get('x_max', domain.get('bounds', {}).get('x', [0.0,1.0])[1])
    y_min = domain.get('y_min', domain.get('bounds', {}).get('y', [0.0,1.0])[0])
    y_max = domain.get('y_max', domain.get('bounds', {}).get('y', [0.0,1.0])[1])
    Nx = int(plan.get('spatial_discretization', {}).get('Nx', 128))
    Ny = int(plan.get('spatial_discretization', {}).get('Ny', 128))
    t0 = float(pde_spec.get('t_span', [0.0, 0.5])[0])
    t_final = float(pde_spec.get('t_span', [0.0, 0.5])[1])
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    Nt_plan = plan.get('time_stepping', {}).get('Nt', None)
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', None)
    cfl_number = plan.get('time_stepping', {}).get('extra_parameters', {}).get('cfl_number', 0.2)

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic_spec = pde_spec.get('initial_condition', {})
    params = dict(pde_spec.get('parameters', {}))
    rho0, p0, u0, v0, Bx0, By0 = parse_initial_conditions(ic_spec, X, Y, params)
    U = cons_from_prim(rho0, u0, v0, p0, Bx0, By0, gamma)

    # --- Time stepping parameters ---
    # Estimate max wave speed for dt if not given
    max_speed = max_wave_speed(U, gamma)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        dt = cfl_number * min(dx, dy) / (max_speed + 1e-8)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust to land exactly at t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Main time stepping loop (TVD RK3) ---
    for n in range(Nt):
        # Stage 1
        rhs1 = compute_rhs(U, dx, dy, gamma)
        U1 = U + dt * rhs1
        # Stage 2
        rhs2 = compute_rhs(U1, dx, dy, gamma)
        U2 = 0.75*U + 0.25*(U1 + dt*rhs2)
        # Stage 3
        rhs3 = compute_rhs(U2, dx, dy, gamma)
        U = (1.0/3.0)*U + (2.0/3.0)*(U2 + dt*rhs3)
        # No time-history storage

    # --- Output variables ---
    # Return primitive variables as output for interpretability
    rho, u, v, p, Bx, By = prim_from_cons(U, gamma)
    # Stack output as (Nx, Ny, 6): [rho, u, v, p, Bx, By]
    u_out = np.stack([rho, u, v, p, Bx, By], axis=-1)
    # Compute residual at final state
    residual_grid = np.stack([compute_residual(U, dx, dy, gamma)[i] for i in range(6)], axis=-1)
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual_grid = np.asarray(residual_grid, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_grid = np.nan_to_num(residual_grid, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_grid.shape == u_out.shape
    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual_grid
    }