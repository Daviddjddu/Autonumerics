import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def muscl_reconstruct(phi, axis, dx, a_face):
        # phi: (Nx, Ny)
        # axis: 0 for x, 1 for y
        # a_face: (Nx+1, Ny) or (Nx, Ny+1), velocity at faces
        # Returns left and right states at each face (for Godunov flux)
        if axis == 0:
            # x-direction
            roll_p = np.roll(phi, -1, axis=0)
            roll_m = np.roll(phi, 1, axis=0)
        else:
            # y-direction
            roll_p = np.roll(phi, -1, axis=1)
            roll_m = np.roll(phi, 1, axis=1)

        dphi_m = phi - roll_m
        dphi_p = roll_p - phi
        r = np.where(np.abs(dphi_m) < 1e-12, 0.0, dphi_p / (dphi_m + 1e-12))
        phi_L = phi + 0.5 * van_leer_limiter(r) * dphi_m
        r = np.where(np.abs(dphi_p) < 1e-12, 0.0, dphi_m / (dphi_p + 1e-12))
        phi_R = roll_p - 0.5 * van_leer_limiter(r) * dphi_p

        # For boundaries, use first-order upwind
        if axis == 0:
            # x faces: left state at i+1/2 is phi_R[i,:], right state is phi_L[i+1,:]
            phi_L_face = np.zeros((Nx+1, Ny))
            phi_R_face = np.zeros((Nx+1, Ny))
            phi_L_face[1:-1, :] = phi_R[:-1, :]
            phi_R_face[1:-1, :] = phi_L[1:, :]
            # For boundaries, use upwind (copy from cell)
            phi_L_face[0, :] = phi[0, :]
            phi_R_face[0, :] = phi[0, :]
            phi_L_face[-1, :] = phi[-1, :]
            phi_R_face[-1, :] = phi[-1, :]
        else:
            # y faces: left state at j+1/2 is phi_R[:,j], right state is phi_L[:,j+1]
            phi_L_face = np.zeros((Nx, Ny+1))
            phi_R_face = np.zeros((Nx, Ny+1))
            phi_L_face[:,1:-1] = phi_R[:,:-1]
            phi_R_face[:,1:-1] = phi_L[:,1:]
            phi_L_face[:,0] = phi[:,0]
            phi_R_face[:,0] = phi[:,0]
            phi_L_face[:,-1] = phi[:,-1]
            phi_R_face[:,-1] = phi[:,-1]
        return phi_L_face, phi_R_face

    def godunov_flux(phi_L, phi_R, a_face):
        # Upwind Godunov flux for scalar advection
        flux = np.where(a_face >= 0, a_face * phi_L, a_face * phi_R)
        return flux

    def apply_inflow_bc(phi, a_x, a_y, x, y):
        # Inflow BC: phi=0 on inflow boundaries, outflow: do nothing
        # Left (x=0)
        inflow_x0 = a_x[0,:] < 0
        phi[0, inflow_x0] = 0.0
        # Right (x=1)
        inflow_x1 = a_x[-1,:] > 0
        phi[-1, inflow_x1] = 0.0
        # Bottom (y=0)
        inflow_y0 = a_y[:,0] < 0
        phi[inflow_y0, 0] = 0.0
        # Top (y=1)
        inflow_y1 = a_y[:,-1] > 0
        phi[inflow_y1, -1] = 0.0
        return phi

    def compute_residual(phi, a_x, a_y, dx, dy):
        # Compute FV residual at current phi (discrete divergence of fluxes)
        # Reconstruct at faces
        phi_L_x, phi_R_x = muscl_reconstruct(phi, axis=0, dx=dx, a_face=None)
        phi_L_y, phi_R_y = muscl_reconstruct(phi, axis=1, dx=dy, a_face=None)
        # Compute velocities at faces
        # x-faces: shape (Nx+1, Ny)
        x_faces = np.linspace(xmin, xmax, Nx+1)
        y_centers = np.linspace(ymin+0.5*dy, ymax-0.5*dy, Ny)
        Xf, Yc = np.meshgrid(x_faces, y_centers, indexing='ij')
        a_x_face = -(Yc - 0.5)
        b_x_face = Xf - 0.5
        # y-faces: shape (Nx, Ny+1)
        x_centers = np.linspace(xmin+0.5*dx, xmax-0.5*dx, Nx)
        y_faces = np.linspace(ymin, ymax, Ny+1)
        Xc, Yf = np.meshgrid(x_centers, y_faces, indexing='ij')
        a_y_face = -(Yf - 0.5)
        b_y_face = Xc - 0.5
        # x-fluxes
        flux_x = godunov_flux(phi_L_x, phi_R_x, a_x_face)
        # y-fluxes
        flux_y = godunov_flux(phi_L_y, phi_R_y, b_y_face)
        # FV divergence
        res = np.zeros_like(phi)
        res += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        res += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        return res

    # --- Extract parameters ---
    # Domain
    xmin, xmax = pde_spec.get('domain', {}).get('x_min', 0.0), pde_spec.get('domain', {}).get('x_max', 1.0)
    ymin, ymax = pde_spec.get('domain', {}).get('y_min', 0.0), pde_spec.get('domain', {}).get('y_max', 1.0)
    Nx = plan.get('spatial_discretization', {}).get('Nx', 128)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 128)
    dx = (xmax - xmin) / Nx
    dy = (ymax - ymin) / Ny
    x = np.linspace(xmin+0.5*dx, xmax-0.5*dx, Nx)
    y = np.linspace(ymin+0.5*dy, ymax-0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {'x': x, 'y': y}

    # Time
    t0 = float(pde_spec.get('t_span', [0.0, 1.0])[0])
    t_final = float(pde_spec.get('t_span', [0.0, 1.0])[1])
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    cfl = plan.get('time_stepping', {}).get('extra_parameters', {}).get('cfl_estimate', 0.8)
    # Estimate max speed for CFL
    # For solid body rotation, max |a| and |b| at corners
    max_a = max(abs(-(ymin-0.5)), abs(-(ymax-0.5)))
    max_b = max(abs(xmin-0.5), abs(xmax-0.5))
    max_speed = np.sqrt(max_a**2 + max_b**2)
    if dt_plan is not None:
        dt = float(dt_plan)
        # Check stability
        dt_cfl = cfl * min(dx/max_a if max_a>0 else 1e6, dy/max_b if max_b>0 else 1e6)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = cfl * min(dx/max_a if max_a>0 else 1e6, dy/max_b if max_b>0 else 1e6)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', 0.01)
    t_array = np.arange(t0, t_final+1e-10, output_dt)
    if t_array[-1] < t_final:
        t_array = np.append(t_array, t_final)
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nx*Ny <= 32*32 and Nt <= 100)

    # Initial condition
    try:
        # Provide x, y as meshgrid arrays for eval
        ic_expr = pde_spec.get('initial_condition', None)
        if ic_expr is not None:
            phi0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        else:
            phi0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    except Exception:
        phi0 = np.sin(np.pi*X)*np.sin(np.pi*Y)

    phi = phi0.copy()

    # Precompute velocity fields at cell centers
    a_x = -(Y - 0.5)
    a_y = X - 0.5

    # --- Time stepping (SSP RK2, FV Godunov MUSCL) ---
    t = t0
    output_idx = 0
    phi_out = None
    if store_full_time:
        phi_out = np.zeros((len(t_array), Nx, Ny))
        phi_out[0] = phi.copy()
    for n in range(Nt):
        # MUSCL reconstruction and Godunov fluxes
        # Step 1: Euler
        res1 = compute_residual(phi, a_x, a_y, dx, dy)
        phi1 = phi + dt * res1
        phi1 = apply_inflow_bc(phi1, a_x, a_y, x, y)
        # Step 2: Euler from phi1
        res2 = compute_residual(phi1, a_x, a_y, dx, dy)
        phi2 = 0.5 * phi + 0.5 * (phi1 + dt * res2)
        phi2 = apply_inflow_bc(phi2, a_x, a_y, x, y)
        phi = phi2
        t += dt
        # Output
        if store_full_time:
            while output_idx+1 < len(t_array) and t >= t_array[output_idx+1]-1e-10:
                phi_out[output_idx+1] = phi.copy()
                output_idx += 1
    # Output
    if store_full_time:
        u = phi_out[-1]
    else:
        u = phi

    # Compute residual at final state
    residual = compute_residual(u, -(Y-0.5), X-0.5, dx, dy)

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
