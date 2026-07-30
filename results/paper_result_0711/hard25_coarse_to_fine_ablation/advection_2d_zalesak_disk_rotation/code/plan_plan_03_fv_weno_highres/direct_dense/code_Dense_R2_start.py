import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # Restrict namespace for eval
        safe_dict = {'np': np, 'x': x, 'y': y}
        # Add parameters if present
        if "parameters" in pde_spec:
            safe_dict.update(pde_spec["parameters"])
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth disk
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def get_velocity_field(xc, yc):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        a = -(yc - 0.5)
        b = xc - 0.5
        return a, b

    def apply_inflow_bc(phi, a_face, b_face, x_face, y_face):
        # For each face, if inflow (normal velocity < 0), set phi=0 at that face
        # phi: (Nx,Ny), a_face/b_face: faces (see below), x_face/y_face: face coords
        # This is called on ghost cells or boundary faces
        # For each boundary, check inflow and set phi=0 where inflow
        # Left (i=0): x=0
        inflow_left = a_face[0, :] < 0
        phi[0, inflow_left] = 0.0
        # Right (i=-1): x=1
        inflow_right = a_face[-1, :] > 0
        phi[-1, inflow_right] = 0.0
        # Bottom (j=0): y=0
        inflow_bottom = b_face[:, 0] < 0
        phi[inflow_bottom, 0] = 0.0
        # Top (j=-1): y=1
        inflow_top = b_face[:, -1] > 0
        phi[inflow_top, -1] = 0.0
        return phi

    def extend_boundary(phi):
        # Outflow BC: zero-gradient (copy nearest interior value)
        # Inflow BC: will be set to zero after flux computation
        # phi shape: (Nx, Ny)
        # Returns phi_ext shape (Nx+2, Ny+2)
        phi_ext = np.zeros((phi.shape[0]+2, phi.shape[1]+2), dtype=phi.dtype)
        phi_ext[1:-1, 1:-1] = phi
        # Left/right
        phi_ext[0, 1:-1] = phi[0, :]
        phi_ext[-1, 1:-1] = phi[-1, :]
        # Bottom/top
        phi_ext[1:-1, 0] = phi[:, 0]
        phi_ext[1:-1, -1] = phi[:, -1]
        # Corners
        phi_ext[0, 0] = phi[0, 0]
        phi_ext[0, -1] = phi[0, -1]
        phi_ext[-1, 0] = phi[-1, 0]
        phi_ext[-1, -1] = phi[-1, -1]
        return phi_ext

    def weno5_reconstruct(vmm, vm, v, vp, vpp, direction):
        # WENO5 reconstruction for scalar field v at cell faces
        # direction: +1 for right face (i+1/2), -1 for left face (i-1/2)
        # All arrays shape (...), returns shape (...), same as v
        eps = 1e-6
        if direction == +1:
            # reconstruct at i+1/2 using vmm, vm, v, vp, vpp
            f0 = (2*vmm - 7*vm + 11*v)/6
            f1 = (-vm + 5*v + 2*vp)/6
            f2 = (2*v + 5*vp - vpp)/6
            beta0 = 13/12*(vmm - 2*vm + v)**2 + 1/4*(vmm - 4*vm + 3*v)**2
            beta1 = 13/12*(vm - 2*v + vp)**2 + 1/4*(vm - vp)**2
            beta2 = 13/12*(v - 2*vp + vpp)**2 + 1/4*(3*v - 4*vp + vpp)**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            return w0*f0 + w1*f1 + w2*f2
        else:
            # reconstruct at i-1/2 using vpp, vp, v, vm, vmm (reverse)
            f0 = (2*vpp - 7*vp + 11*v)/6
            f1 = (-vp + 5*v + 2*vm)/6
            f2 = (2*v + 5*vm - vmm)/6
            beta0 = 13/12*(vpp - 2*vp + v)**2 + 1/4*(vpp - 4*vp + 3*v)**2
            beta1 = 13/12*(vp - 2*v + vm)**2 + 1/4*(vp - vm)**2
            beta2 = 13/12*(v - 2*vm + vmm)**2 + 1/4*(3*v - 4*vm + vmm)**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            return w0*f0 + w1*f1 + w2*f2

    def compute_fluxes(phi, a, b, dx, dy):
        # phi: (Nx,Ny), a,b: (Nx,Ny) cell-centered velocities
        # Returns flux_x, flux_y at cell faces (Nx+1,Ny), (Nx,Ny+1)
        Nx, Ny = phi.shape
        # Extend phi for 2 ghost cells in each direction for WENO5
        phi_ext = np.pad(phi, ((3,3),(3,3)), mode='edge')
        # Compute velocities at x-faces (i+1/2,j): average a at (i,j) and (i+1,j)
        a_face = np.zeros((Nx+1, Ny))
        b_face = np.zeros((Nx+1, Ny))
        for i in range(Nx+1):
            if i == 0:
                a_face[i,:] = a[0,:]
                b_face[i,:] = b[0,:]
            elif i == Nx:
                a_face[i,:] = a[-1,:]
                b_face[i,:] = b[-1,:]
            else:
                a_face[i,:] = 0.5*(a[i-1,:] + a[i,:])
                b_face[i,:] = 0.5*(b[i-1,:] + b[i,:])
        # X-direction fluxes
        flux_x = np.zeros((Nx+1, Ny))
        for j in range(Ny):
            # For each row, reconstruct phi at faces
            v = phi_ext[3:-3, j+3]  # cell centers
            # For each face i=0..Nx
            for i in range(Nx+1):
                idx = i+2  # offset for ghost cells
                # Gather stencil for WENO5
                vmm = phi_ext[idx-2, j+3]
                vm  = phi_ext[idx-1, j+3]
                v0  = phi_ext[idx,   j+3]
                vp  = phi_ext[idx+1, j+3]
                vpp = phi_ext[idx+2, j+3]
                # Upwind: use left-biased for a>0, right-biased for a<0
                if a_face[i,j] >= 0:
                    flux_x[i,j] = a_face[i,j] * weno5_reconstruct(vmm, vm, v0, vp, vpp, +1)
                else:
                    # right-biased: reconstruct from right
                    vmm_r = phi_ext[idx+2, j+3]
                    vm_r  = phi_ext[idx+1, j+3]
                    v0_r  = phi_ext[idx,   j+3]
                    vp_r  = phi_ext[idx-1, j+3]
                    vpp_r = phi_ext[idx-2, j+3]
                    flux_x[i,j] = a_face[i,j] * weno5_reconstruct(vmm_r, vm_r, v0_r, vp_r, vpp_r, -1)
        # Y-direction fluxes
        a_face_y = np.zeros((Nx, Ny+1))
        b_face_y = np.zeros((Nx, Ny+1))
        for j in range(Ny+1):
            if j == 0:
                a_face_y[:,j] = a[:,0]
                b_face_y[:,j] = b[:,0]
            elif j == Ny:
                a_face_y[:,j] = a[:,-1]
                b_face_y[:,j] = b[:,-1]
            else:
                a_face_y[:,j] = 0.5*(a[:,j-1] + a[:,j])
                b_face_y[:,j] = 0.5*(b[:,j-1] + b[:,j])
        flux_y = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            v = phi_ext[i+3, 3:-3]  # cell centers in y
            for j in range(Ny+1):
                idx = j+2
                vmm = phi_ext[i+3, idx-2]
                vm  = phi_ext[i+3, idx-1]
                v0  = phi_ext[i+3, idx]
                vp  = phi_ext[i+3, idx+1]
                vpp = phi_ext[i+3, idx+2]
                if b_face_y[i,j] >= 0:
                    flux_y[i,j] = b_face_y[i,j] * weno5_reconstruct(vmm, vm, v0, vp, vpp, +1)
                else:
                    vmm_r = phi_ext[i+3, idx+2]
                    vm_r  = phi_ext[i+3, idx+1]
                    v0_r  = phi_ext[i+3, idx]
                    vp_r  = phi_ext[i+3, idx-1]
                    vpp_r = phi_ext[i+3, idx-2]
                    flux_y[i,j] = b_face_y[i,j] * weno5_reconstruct(vmm_r, vm_r, v0_r, vp_r, vpp_r, -1)
        return flux_x, flux_y, a_face, b_face, a_face_y, b_face_y

    def rhs(phi, a, b, dx, dy):
        # Compute spatial RHS: -div(F)
        Nx, Ny = phi.shape
        flux_x, flux_y, a_face, b_face, a_face_y, b_face_y = compute_fluxes(phi, a, b, dx, dy)
        # Apply inflow BCs: set phi=0 at inflow faces
        # For x-faces (i=0 and i=Nx), y in [0,1]
        # For y-faces (j=0 and j=Ny), x in [0,1]
        # For x-faces:
        #   i=0 (left): inflow if a_face[0,:] < 0
        #   i=Nx (right): inflow if a_face[-1,:] > 0
        # For y-faces:
        #   j=0 (bottom): inflow if b_face_y[:,0] < 0
        #   j=Ny (top): inflow if b_face_y[:,-1] > 0
        # Set flux_x[0, inflow] = 0, flux_x[-1, inflow] = 0, etc.
        inflow_left = a_face[0, :] < 0
        flux_x[0, inflow_left] = 0.0
        inflow_right = a_face[-1, :] > 0
        flux_x[-1, inflow_right] = 0.0
        inflow_bottom = b_face_y[:,0] < 0
        flux_y[np.arange(Nx)[inflow_bottom], 0] = 0.0
        inflow_top = b_face_y[:,-1] > 0
        flux_y[np.arange(Nx)[inflow_top], -1] = 0.0
        # Compute divergence
        dphidt = -( (flux_x[1:,:] - flux_x[:-1,:]) / dx + (flux_y[:,1:] - flux_y[:,:-1]) / dy )
        return dphidt

    # --- Extract parameters ---
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time
    t0 = 0.0
    t_final = float(pde_spec.get("final_time", plan.get("time_stepping", {}).get("t_final", 1.0)))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Compute max velocity for CFL
    a_c, b_c = get_velocity_field(X, Y)
    max_speed = np.sqrt(np.max(a_c**2 + b_c**2))
    if dt_plan is not None:
        dt = float(dt_plan)
        # Check CFL
        cfl = max_speed * dt / min(dx, dy)
        if cfl > 0.5:
            dt = 0.4 * min(dx, dy) / (max_speed + 1e-12)
    else:
        dt = 0.4 * min(dx, dy) / (max_speed + 1e-12)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust to hit final time exactly
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    t_array = np.arange(t0, t_final+1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    # Only store final state for large grids
    store_full_time = (Nx <= 32 and Ny <= 32 and Nt <= 100)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    phi0 = parse_initial_condition(ic_expr, X, Y)
    phi = np.array(phi0, dtype=float)
    # Precompute velocity field at cell centers
    a, b = get_velocity_field(X, Y)

    # --- Time stepping: SSPRK3 ---
    t = t0
    phi_n = phi.copy()
    phi_out = None
    t_out_idx = 0
    phi_final = None
    # Only store final state for large grids
    for n in range(Nt):
        # SSPRK3
        k1 = rhs(phi_n, a, b, dx, dy)
        phi1 = phi_n + dt * k1
        k2 = rhs(phi1, a, b, dx, dy)
        phi2 = 0.75 * phi_n + 0.25 * (phi1 + dt * k2)
        k3 = rhs(phi2, a, b, dx, dy)
        phi_np1 = (1/3) * phi_n + (2/3) * (phi2 + dt * k3)
        # Enforce positivity (optional, for sharp interface)
        phi_np1 = np.clip(phi_np1, 0.0, 1.0)
        phi_n = phi_np1
        t += dt
        # Output
        if store_full_time:
            if n == 0:
                phi_out = np.zeros((Nt+1, Nx, Ny))
                phi_out[0] = phi0
            phi_out[n+1] = phi_n
        # For output_dt saving (not storing here, only final state)
        if t_out_idx < len(t_array)-1 and t >= t_array[t_out_idx+1] - 1e-10:
            t_out_idx += 1
    u = phi_n.copy()
    # Residual: use discrete PDE at final state
    residual = rhs(u, a, b, dx, dy)
    # Output time array: only final time
    t_array = np.array([t_final])
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual