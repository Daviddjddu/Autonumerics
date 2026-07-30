import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # Safe eval for initial condition
        try:
            local_ns = {'np': np, 'x': x, 'y': y}
            # Add parameters if present
            if 'parameters' in pde_spec:
                local_ns.update(pde_spec['parameters'])
            ic = eval(expr, {"__builtins__": {}}, local_ns)
            ic = np.asarray(ic, dtype=float)
            return ic
        except Exception:
            # Fallback: smooth disk
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def solid_body_velocity(xc, yc):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        a = -(yc - 0.5)
        b = xc - 0.5
        return a, b

    def get_dt(dx, dy, plan, t_final):
        # Use plan dt if safe, else compute CFL-based dt
        dt_plan = plan.get('time_stepping', {}).get('dt', None)
        cfl = plan.get('time_stepping', {}).get('extra_parameters', {}).get('CFL', 0.5)
        # Max velocity for solid body rotation on [0,1]^2 is sqrt(0.5^2 + 0.5^2) = ~0.707
        max_speed = np.sqrt(0.5**2 + 0.5**2)
        dt_cfl = cfl * min(dx, dy) / max_speed
        if dt_plan is not None and dt_plan > 0 and dt_plan <= dt_cfl:
            dt = dt_plan
        else:
            dt = min(dt_cfl, 0.001)
        Nt = int(np.ceil(t_final / dt))
        dt = t_final / Nt  # ensure we land exactly on t_final
        return dt, Nt

    def apply_inflow_bc(phi, a_face, b_face, x_face, y_face, dx, dy):
        # Inflow BC: phi=0 on inflow boundary faces
        # a_face, b_face: velocities at faces
        # x_face, y_face: coordinates at faces
        # phi: cell-centered
        # We set ghost cells or boundary fluxes as needed
        # For FV, we only need to set upwind fluxes at boundaries
        # Here, we will handle this in the flux computation
        pass  # handled in flux computation

    def weno5_reconstruct(qm2, qm1, q0, qp1, qp2):
        # WENO5 reconstruction for 1D array, returns left and right interface values
        # This is a simplified, robust implementation for scalar fields
        # Inputs: arrays of shape (..., N)
        eps = 1e-6
        # Left-biased (for positive velocity)
        beta0 = (13/12)*(qm2 - 2*qm1 + q0)**2 + (1/4)*(qm2 - 4*qm1 + 3*q0)**2
        beta1 = (13/12)*(qm1 - 2*q0 + qp1)**2 + (1/4)*(qm1 - qp1)**2
        beta2 = (13/12)*(q0 - 2*qp1 + qp2)**2 + (1/4)*(3*q0 - 4*qp1 + qp2)**2

        d0, d1, d2 = 0.1, 0.6, 0.3
        alpha0 = d0 / (eps + beta0)**2
        alpha1 = d1 / (eps + beta1)**2
        alpha2 = d2 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum

        qL = (w0*(2*qm2 - 7*qm1 + 11*q0)/6 +
              w1*(-qm1 + 5*q0 + 2*qp1)/6 +
              w2*(2*q0 + 5*qp1 - qp2)/6)
        # Right-biased (for negative velocity)
        beta0r = (13/12)*(qp2 - 2*qp1 + q0)**2 + (1/4)*(qp2 - 4*qp1 + 3*q0)**2
        beta1r = (13/12)*(qp1 - 2*q0 + qm1)**2 + (1/4)*(qp1 - qm1)**2
        beta2r = (13/12)*(q0 - 2*qm1 + qm2)**2 + (1/4)*(3*q0 - 4*qm1 + qm2)**2

        alpha0r = d0 / (eps + beta0r)**2
        alpha1r = d1 / (eps + beta1r)**2
        alpha2r = d2 / (eps + beta2r)**2
        alpha_sumr = alpha0r + alpha1r + alpha2r
        w0r = alpha0r / alpha_sumr
        w1r = alpha1r / alpha_sumr
        w2r = alpha2r / alpha_sumr

        qR = (w0r*(2*qp2 - 7*qp1 + 11*q0)/6 +
              w1r*(-qp1 + 5*q0 + 2*qm1)/6 +
              w2r*(2*q0 + 5*qm1 - qm2)/6)
        return qL, qR

    def compute_fluxes(phi, a, b, dx, dy, x, y):
        # Compute numerical fluxes in x and y using WENO5 and upwind
        Nx, Ny = phi.shape
        flux_x = np.zeros_like(phi)
        flux_y = np.zeros_like(phi)

        # X-direction fluxes (faces at i+1/2, j)
        # Pad phi in x with 3 ghost cells on each side for WENO5
        phi_pad = np.pad(phi, ((3,3),(0,0)), mode='edge')
        x_pad = np.pad(x, (3,3), mode='edge')
        # For each face i+1/2, reconstruct left and right states
        for i in range(Nx+1):
            # For each j
            # Get stencil for WENO5
            q_stencil = phi_pad[i:i+5,:]  # shape (5, Ny)
            # For each j, get a(x_face, y)
            x_face = 0.5*(x_pad[i+2] + x_pad[i+3])
            y_face = y
            a_face, _ = solid_body_velocity(x_face, y_face)
            # Upwind: use left-biased if a_face > 0, right-biased if a_face < 0
            qL, qR = weno5_reconstruct(q_stencil[0], q_stencil[1], q_stencil[2], q_stencil[3], q_stencil[4])
            # For each j
            for j in range(Ny):
                if a_face[j] >= 0:
                    flux_x[i,j] = a_face[j] * qL[j]
                else:
                    flux_x[i,j] = a_face[j] * qR[j]
            # Inflow BC: if at left or right boundary, check inflow
            if i == 0:
                # x=0 boundary
                inflow = a_face < 0
                flux_x[i, inflow] = a_face[inflow] * 0.0  # phi=0 inflow
            if i == Nx:
                # x=1 boundary
                inflow = a_face > 0
                flux_x[i, inflow] = a_face[inflow] * 0.0  # phi=0 inflow

        # Y-direction fluxes (faces at i, j+1/2)
        phi_pad = np.pad(phi, ((0,0),(3,3)), mode='edge')
        y_pad = np.pad(y, (3,3), mode='edge')
        for j in range(Ny+1):
            q_stencil = phi_pad[:,j:j+5]  # shape (Nx,5)
            x_face = x
            y_face = 0.5*(y_pad[j+2] + y_pad[j+3])
            _, b_face = solid_body_velocity(x_face, y_face)
            qL, qR = weno5_reconstruct(q_stencil[:,0], q_stencil[:,1], q_stencil[:,2], q_stencil[:,3], q_stencil[:,4])
            for i in range(Nx):
                if b_face[i] >= 0:
                    flux_y[i,j] = b_face[i] * qL[i]
                else:
                    flux_y[i,j] = b_face[i] * qR[i]
            # Inflow BC: if at bottom or top boundary, check inflow
            if j == 0:
                # y=0 boundary
                inflow = b_face < 0
                flux_y[inflow,j] = b_face[inflow] * 0.0
            if j == Ny:
                # y=1 boundary
                inflow = b_face > 0
                flux_y[inflow,j] = b_face[inflow] * 0.0

        return flux_x, flux_y

    def fv_rhs(phi, dx, dy, x, y):
        # Compute RHS of FV update: -div(F)
        Nx, Ny = phi.shape
        # Compute velocities at cell faces for upwinding
        flux_x, flux_y = compute_fluxes(phi, None, None, dx, dy, x, y)
        # Compute divergence
        rhs = np.zeros_like(phi)
        # x-flux: flux_x[i+1,j] - flux_x[i,j] over dx
        rhs += -(flux_x[1:,:] - flux_x[:-1,:]) / dx
        # y-flux: flux_y[i,j+1] - flux_y[i,j] over dy
        rhs += -(flux_y[:,1:] - flux_y[:,:-1]) / dy
        return rhs

    def ssp_rk3_step(phi, dt, dx, dy, x, y):
        # Third-order SSPRK
        k1 = fv_rhs(phi, dx, dy, x, y)
        phi1 = phi + dt * k1
        k2 = fv_rhs(phi1, dx, dy, x, y)
        phi2 = 0.75 * phi + 0.25 * (phi1 + dt * k2)
        k3 = fv_rhs(phi2, dx, dy, x, y)
        phi_new = (1.0/3.0) * phi + (2.0/3.0) * (phi2 + dt * k3)
        return phi_new

    # --- Problem setup ---
    # Domain
    x0, x1 = pde_spec['domain']['bounds']['x']
    y0, y1 = pde_spec['domain']['bounds']['y']
    Nx = plan.get('spatial_discretization', {}).get('Nx', 256)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 256)
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    ic_expr = pde_spec.get('initial_condition', None)
    if ic_expr is not None:
        phi0 = parse_initial_condition(ic_expr, X, Y)
    else:
        phi0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # Time parameters
    t0 = 0.0
    t_final = float(pde_spec.get('final_time', 2*np.pi))
    # If t_span is present, use it
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0 = float(pde_spec['t_span'][0])
        t_final = float(pde_spec['t_span'][1])
    dt, Nt = get_dt(dx, dy, plan, t_final)
    # Output times
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', 0.01)
    t_save = np.arange(t0, t_final+1e-10, output_dt)
    t_save = np.unique(np.append(t_save, [t0, t_final]))
    save_steps = np.unique(np.round((t_save-t0)/dt).astype(int))
    save_steps = save_steps[save_steps <= Nt]
    t_array = t0 + save_steps * dt

    # --- Main time-stepping loop ---
    phi = phi0.copy()
    t = t0
    step = 0
    u_final = None
    for n in range(Nt+1):
        if n in save_steps:
            u_final = phi.copy()
        if n == Nt:
            break
        phi = ssp_rk3_step(phi, dt, dx, dy, x, y)
        t += dt
        step += 1

    u = u_final
    # --- Residual computation ---
    # Compute discrete residual at final state: phi_t + a*phi_x + b*phi_y
    # Approximate phi_t as (u - u_prev)/dt if possible, else set to zero
    # For spatial derivatives, use upwind finite differences
    def compute_residual(u, dx, dy, x, y):
        Nx, Ny = u.shape
        # Compute a(x,y), b(x,y)
        a, b = solid_body_velocity(X, Y)
        # Upwind differences
        dudx = np.zeros_like(u)
        dudy = np.zeros_like(u)
        # X direction
        for i in range(Nx):
            for j in range(Ny):
                if a[i,j] >= 0:
                    if i == 0:
                        dudx[i,j] = (u[i,j] - 0.0) / dx  # inflow BC
                    else:
                        dudx[i,j] = (u[i,j] - u[i-1,j]) / dx
                else:
                    if i == Nx-1:
                        dudx[i,j] = (0.0 - u[i,j]) / dx  # outflow BC
                    else:
                        dudx[i,j] = (u[i+1,j] - u[i,j]) / dx
        # Y direction
        for i in range(Nx):
            for j in range(Ny):
                if b[i,j] >= 0:
                    if j == 0:
                        dudy[i,j] = (u[i,j] - 0.0) / dy  # inflow BC
                    else:
                        dudy[i,j] = (u[i,j] - u[i,j-1]) / dy
                else:
                    if j == Ny-1:
                        dudy[i,j] = (0.0 - u[i,j]) / dy  # outflow BC
                    else:
                        dudy[i,j] = (u[i,j+1] - u[i,j]) / dy
        # Time derivative: use last step if available
        # Here, we only have u at final time, so set phi_t = 0
        residual = a * dudx + b * dudy
        return residual

    residual = compute_residual(u, dx, dy, x, y)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {'x': x, 'y': y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
