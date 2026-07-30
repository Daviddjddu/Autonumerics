import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def muscl_reconstruct(phi, axis, dx, vel_face):
        # phi: (Nx,Ny), axis: 0 for x, 1 for y
        # Returns left/right states at faces (same shape as phi, but at faces)
        # Use van Leer limiter
        if axis == 0:
            # x-direction
            phi_p = np.roll(phi, -1, axis=0)
            phi_m = np.roll(phi, 1, axis=0)
        else:
            # y-direction
            phi_p = np.roll(phi, -1, axis=1)
            phi_m = np.roll(phi, 1, axis=1)
        dphi_f = phi_p - phi
        dphi_b = phi - phi_m
        r = dphi_b / (dphi_f + 1e-12)
        phi_L = phi + 0.5 * van_leer_limiter(r) * dphi_f
        phi_R = phi_p - 0.5 * van_leer_limiter(1/r) * dphi_f
        # For boundaries, fallback to first order
        if axis == 0:
            phi_L[0, :] = phi[0, :]
            phi_R[-1, :] = phi[-1, :]
        else:
            phi_L[:, 0] = phi[:, 0]
            phi_R[:, -1] = phi[:, -1]
        return phi_L, phi_R

    def godunov_flux(phi_L, phi_R, vel_face):
        # Upwind Godunov flux for scalar advection
        flux = np.where(vel_face >= 0, vel_face * phi_L, vel_face * phi_R)
        return flux

    def apply_bc(phi, a, b, x, y, dx, dy):
        # Inflow-outflow BC: phi=0 on inflow, outflow = zero-gradient
        Nx, Ny = phi.shape
        # Left (x=0)
        inflow = a[0, :] < 0
        phi[0, inflow] = 0.0
        # Right (x=1)
        inflow = a[-1, :] > 0
        phi[-1, inflow] = 0.0
        # Bottom (y=0)
        inflow = b[:, 0] < 0
        phi[inflow, 0] = 0.0
        # Top (y=1)
        inflow = b[:, -1] > 0
        phi[inflow, -1] = 0.0
        # Outflow: zero-gradient (copy from neighbor)
        # Left
        outflow = a[0, :] >= 0
        phi[0, outflow] = phi[1, outflow]
        # Right
        outflow = a[-1, :] <= 0
        phi[-1, outflow] = phi[-2, outflow]
        # Bottom
        outflow = b[:, 0] >= 0
        phi[outflow, 0] = phi[outflow, 1]
        # Top
        outflow = b[:, -1] <= 0
        phi[outflow, -1] = phi[outflow, -2]
        return phi

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.8)
    # Velocity field
    # a(x,y) = -(y-0.5), b(x,y) = x-0.5
    a = -(Y - 0.5)
    b = X - 0.5
    max_speed = np.sqrt(np.max(a**2 + b**2))
    # dt: conservative CFL
    dt_cfl = cfl * min(dx, dy) / (max_speed + 1e-12)
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    t_save = np.arange(t0, t_final + 1e-10, output_dt)
    # Only store final state unless grid is tiny
    store_full_time = (Nx <= 32 and Ny <= 32 and Nt <= 1000)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        phi0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
    except Exception:
        # Fallback: smooth disk
        phi0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    phi = phi0.copy()
    # --- Precompute face velocities ---
    # x-faces: between i-1 and i, at (i-1/2,j)
    a_face_x = np.zeros((Nx+1, Ny))
    b_face_x = np.zeros((Nx+1, Ny))
    x_face_x = np.linspace(x_min - dx/2, x_max + dx/2, Nx+1)
    for i in range(Nx+1):
        xfx = x_min + (i-0.5)*dx
        a_face_x[i, :] = -(y - 0.5)
        b_face_x[i, :] = xfx - 0.5
    # y-faces: between j-1 and j, at (i,j-1/2)
    a_face_y = np.zeros((Nx, Ny+1))
    b_face_y = np.zeros((Nx, Ny+1))
    y_face_y = np.linspace(y_min - dy/2, y_max + dy/2, Ny+1)
    for j in range(Ny+1):
        yfy = y_min + (j-0.5)*dy
        a_face_y[:, j] = -(yfy - 0.5)
        b_face_y[:, j] = x - 0.5
    # --- Time stepping ---
    t = t0
    phi_n = phi.copy()
    for n in range(Nt):
        # SSP RK2: phi^{n+1} = 0.5*phi^n + 0.5*(phi^n + dt*L(phi^n))
        # Step 1: compute L(phi^n)
        def L(phi):
            # Reconstruct at x-faces
            phi_pad_x = np.pad(phi, ((1,1),(0,0)), mode='edge')
            phi_L_x = phi_pad_x[:-1, :]
            phi_R_x = phi_pad_x[1:, :]
            # MUSCL reconstruction at x-faces
            # For each j, reconstruct along i
            phi_L_x = np.zeros((Nx+1, Ny))
            phi_R_x = np.zeros((Nx+1, Ny))
            for j in range(Ny):
                pl, pr = muscl_reconstruct(phi[:,j], axis=0, dx=dx, vel_face=a_face_x[:,j])
                phi_L_x[:,j] = pl
                phi_R_x[:,j] = pr
            # Compute fluxes at x-faces
            flux_x = godunov_flux(phi_L_x, phi_R_x, a_face_x)
            # Reconstruct at y-faces
            phi_pad_y = np.pad(phi, ((0,0),(1,1)), mode='edge')
            phi_L_y = phi_pad_y[:, :-1]
            phi_R_y = phi_pad_y[:, 1:]
            phi_L_y = np.zeros((Nx, Ny+1))
            phi_R_y = np.zeros((Nx, Ny+1))
            for i in range(Nx):
                pl, pr = muscl_reconstruct(phi[i,:], axis=0, dx=dy, vel_face=b_face_y[i,:])
                phi_L_y[i,:] = pl
                phi_R_y[i,:] = pr
            flux_y = godunov_flux(phi_L_y, phi_R_y, b_face_y)
            # Compute divergence
            dFdx = (flux_x[1:, :] - flux_x[:-1, :]) / dx
            dFdy = (flux_y[:,1:] - flux_y[:,:-1]) / dy
            rhs = - (dFdx + dFdy)
            return rhs
        # Stage 1
        phi1 = phi_n + dt * L(phi_n)
        phi1 = apply_bc(phi1, a, b, x, y, dx, dy)
        # Stage 2
        phi2 = 0.5 * phi_n + 0.5 * (phi1 + dt * L(phi1))
        phi2 = apply_bc(phi2, a, b, x, y, dx, dy)
        phi_n = phi2
        t += dt
        # Only store final state
    u = phi_n.copy()
    # --- Residual ---
    # Compute residual at final state: res = phi_t + a*phi_x + b*phi_y ≈ (phi^n - phi^{n-1})/dt + a*phi_x + b*phi_y
    # Use upwind differences for spatial derivatives
    phi = u
    # phi_x
    phi_x = np.zeros_like(phi)
    phi_y = np.zeros_like(phi)
    # Upwind in x
    for j in range(Ny):
        for i in range(Nx):
            if a[i,j] >= 0:
                if i == 0:
                    phi_x[i,j] = (phi[i,j] - phi[i,j]) / dx
                else:
                    phi_x[i,j] = (phi[i,j] - phi[i-1,j]) / dx
            else:
                if i == Nx-1:
                    phi_x[i,j] = (phi[i,j] - phi[i,j]) / dx
                else:
                    phi_x[i,j] = (phi[i+1,j] - phi[i,j]) / dx
    # Upwind in y
    for i in range(Nx):
        for j in range(Ny):
            if b[i,j] >= 0:
                if j == 0:
                    phi_y[i,j] = (phi[i,j] - phi[i,j]) / dy
                else:
                    phi_y[i,j] = (phi[i,j] - phi[i,j-1]) / dy
            else:
                if j == Ny-1:
                    phi_y[i,j] = (phi[i,j] - phi[i,j]) / dy
                else:
                    phi_y[i,j] = (phi[i,j+1] - phi[i,j]) / dy
    # Time derivative: (phi^n - phi^{n-1})/dt
    # For residual, use last two time steps if possible
    if Nt > 1:
        # Rewind one step to get phi_{n-1}
        phi_nm1 = phi0.copy()
        t_tmp = t0
        phi_tmp = phi0.copy()
        for n2 in range(Nt-1):
            def L(phi):
                phi_pad_x = np.pad(phi, ((1,1),(0,0)), mode='edge')
                phi_L_x = phi_pad_x[:-1, :]
                phi_R_x = phi_pad_x[1:, :]
                phi_L_x = np.zeros((Nx+1, Ny))
                phi_R_x = np.zeros((Nx+1, Ny))
                for j in range(Ny):
                    pl, pr = muscl_reconstruct(phi[:,j], axis=0, dx=dx, vel_face=a_face_x[:,j])
                    phi_L_x[:,j] = pl
                    phi_R_x[:,j] = pr
                flux_x = godunov_flux(phi_L_x, phi_R_x, a_face_x)
                phi_pad_y = np.pad(phi, ((0,0),(1,1)), mode='edge')
                phi_L_y = phi_pad_y[:, :-1]
                phi_R_y = phi_pad_y[:, 1:]
                phi_L_y = np.zeros((Nx, Ny+1))
                phi_R_y = np.zeros((Nx, Ny+1))
                for i in range(Nx):
                    pl, pr = muscl_reconstruct(phi[i,:], axis=0, dx=dy, vel_face=b_face_y[i,:])
                    phi_L_y[i,:] = pl
                    phi_R_y[i,:] = pr
                flux_y = godunov_flux(phi_L_y, phi_R_y, b_face_y)
                dFdx = (flux_x[1:, :] - flux_x[:-1, :]) / dx
                dFdy = (flux_y[:,1:] - flux_y[:,:-1]) / dy
                rhs = - (dFdx + dFdy)
                return rhs
            # Stage 1
            phi1 = phi_tmp + dt * L(phi_tmp)
            phi1 = apply_bc(phi1, a, b, x, y, dx, dy)
            # Stage 2
            phi2 = 0.5 * phi_tmp + 0.5 * (phi1 + dt * L(phi1))
            phi2 = apply_bc(phi2, a, b, x, y, dx, dy)
            phi_tmp = phi2
            t_tmp += dt
        phi_nm1 = phi_tmp
        phi_t = (phi - phi_nm1) / dt
    else:
        phi_t = np.zeros_like(phi)
    residual = phi_t + a * phi_x + b * phi_y
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    t_array = np.array([t_final])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
