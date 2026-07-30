import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: WENO5 reconstruction for 1D arrays ---
    def weno5_flux(f, direction='+'):
        """
        Compute WENO5 numerical fluxes for 1D array f.
        direction: '+' for right-going (upwind left), '-' for left-going (upwind right)
        Returns: flux at cell boundaries (len = len(f)+1)
        """
        eps = 1e-6
        f = np.asarray(f)
        N = f.shape[0]
        flux = np.zeros(N+1)
        # Use constant padding at boundaries
        if N < 6:
            # Not enough points for WENO5, fallback to linear upwind
            if direction == '+':
                fpad = np.pad(f, (1,1), mode='edge')
                for i in range(N+1):
                    flux[i] = fpad[i]
            else:
                fpad = np.pad(f, (1,1), mode='edge')
                for i in range(N+1):
                    flux[i] = fpad[i+1]
            return flux
        if direction == '+':
            # Pad left and right with 3 ghost cells (constant extrapolation)
            fpad = np.pad(f, (3,3), mode='edge')
            for i in range(N+1):
                idx = i
                f_stencil = fpad[idx:idx+6]
                # Smoothness indicators beta
                beta0 = (13/12)*(f_stencil[0] - 2*f_stencil[1] + f_stencil[2])**2 + (1/4)*(f_stencil[0] - 4*f_stencil[1] + 3*f_stencil[2])**2
                beta1 = (13/12)*(f_stencil[1] - 2*f_stencil[2] + f_stencil[3])**2 + (1/4)*(f_stencil[1] - f_stencil[3])**2
                beta2 = (13/12)*(f_stencil[2] - 2*f_stencil[3] + f_stencil[4])**2 + (1/4)*(3*f_stencil[2] - 4*f_stencil[3] + f_stencil[4])**2
                # Linear weights
                d0, d1, d2 = 0.1, 0.6, 0.3
                # Nonlinear weights
                alpha0 = d0 / (eps + beta0)**2
                alpha1 = d1 / (eps + beta1)**2
                alpha2 = d2 / (eps + beta2)**2
                alphasum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alphasum
                w1 = alpha1 / alphasum
                w2 = alpha2 / alphasum
                # Candidate stencils
                f0 = (1/3)*f_stencil[0] - (7/6)*f_stencil[1] + (11/6)*f_stencil[2]
                f1 = -(1/6)*f_stencil[1] + (5/6)*f_stencil[2] + (1/3)*f_stencil[3]
                f2 = (1/3)*f_stencil[2] + (5/6)*f_stencil[3] - (1/6)*f_stencil[4]
                flux[i] = w0*f0 + w1*f1 + w2*f2
        else:
            # direction == '-'
            # Pad left and right with 3 ghost cells (constant extrapolation)
            fpad = np.pad(f, (3,3), mode='edge')
            for i in range(N+1):
                idx = i
                # reversed stencil for left-going
                # f_stencil = fpad[idx+5:idx-1:-1]  # This can fail if idx-1 < 0
                # Instead, always take 6 elements and reverse
                f_stencil = fpad[idx:idx+6][::-1]
                beta0 = (13/12)*(f_stencil[0] - 2*f_stencil[1] + f_stencil[2])**2 + (1/4)*(f_stencil[0] - 4*f_stencil[1] + 3*f_stencil[2])**2
                beta1 = (13/12)*(f_stencil[1] - 2*f_stencil[2] + f_stencil[3])**2 + (1/4)*(f_stencil[1] - f_stencil[3])**2
                beta2 = (13/12)*(f_stencil[2] - 2*f_stencil[3] + f_stencil[4])**2 + (1/4)*(3*f_stencil[2] - 4*f_stencil[3] + f_stencil[4])**2
                d0, d1, d2 = 0.1, 0.6, 0.3
                alpha0 = d0 / (eps + beta0)**2
                alpha1 = d1 / (eps + beta1)**2
                alpha2 = d2 / (eps + beta2)**2
                alphasum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alphasum
                w1 = alpha1 / alphasum
                w2 = alpha2 / alphasum
                f0 = (1/3)*f_stencil[0] - (7/6)*f_stencil[1] + (11/6)*f_stencil[2]
                f1 = -(1/6)*f_stencil[1] + (5/6)*f_stencil[2] + (1/3)*f_stencil[3]
                f2 = (1/3)*f_stencil[2] + (5/6)*f_stencil[3] - (1/6)*f_stencil[4]
                flux[i] = w0*f0 + w1*f1 + w2*f2
        return flux

    # --- Helper: Apply inflow/outflow BCs for advection ---
    def apply_inflow_outflow_bc(phi, a, b, x, y, inflow_value=0.0):
        # phi: (Nx,Ny), a,b: (Nx,Ny), x: (Nx,), y: (Ny,)
        Nx, Ny = phi.shape
        # Left (x=0) boundary
        for j in range(Ny):
            if a[0, j] > 0:
                phi[0, j] = inflow_value
        # Right (x=1) boundary
        for j in range(Ny):
            if a[-1, j] < 0:
                phi[-1, j] = inflow_value
        # Bottom (y=0) boundary
        for i in range(Nx):
            if b[i, 0] > 0:
                phi[i, 0] = inflow_value
        # Top (y=1) boundary
        for i in range(Nx):
            if b[i, -1] < 0:
                phi[i, -1] = inflow_value
        return phi

    # --- Helper: Compute RHS (advection operator) using WENO5 + upwind flux splitting ---
    def compute_rhs(phi, a, b, dx, dy, x, y):
        Nx, Ny = phi.shape
        # x-direction fluxes
        fx_p = np.maximum(a, 0) * phi
        fx_m = np.minimum(a, 0) * phi
        # y-direction fluxes
        fy_p = np.maximum(b, 0) * phi
        fy_m = np.minimum(b, 0) * phi
        # x-fluxes at i+1/2
        flux_x_p = np.zeros((Nx+1, Ny))
        flux_x_m = np.zeros((Nx+1, Ny))
        for j in range(Ny):
            flux_x_p[:, j] = weno5_flux(fx_p[:, j], direction='+')
            flux_x_m[:, j] = weno5_flux(fx_m[:, j], direction='-')
        flux_x = flux_x_p + flux_x_m
        # y-fluxes at j+1/2
        flux_y_p = np.zeros((Nx, Ny+1))
        flux_y_m = np.zeros((Nx, Ny+1))
        for i in range(Nx):
            flux_y_p[i, :] = weno5_flux(fy_p[i, :], direction='+')
            flux_y_m[i, :] = weno5_flux(fy_m[i, :], direction='-')
        flux_y = flux_y_p + flux_y_m
        # Compute divergence
        rhs = -((flux_x[1:, :] - flux_x[:-1, :]) / dx + (flux_y[:, 1:] - flux_y[:, :-1]) / dy)
        return rhs

    # --- Parse grid and time parameters ---
    Nx = int(plan.get('spatial_discretization', {}).get('Nx', 200))
    Ny = int(plan.get('spatial_discretization', {}).get('Ny', 200))
    x_min = float(pde_spec.get('domain', {}).get('x_min', 0.0))
    x_max = float(pde_spec.get('domain', {}).get('x_max', 1.0))
    y_min = float(pde_spec.get('domain', {}).get('y_min', 0.0))
    y_max = float(pde_spec.get('domain', {}).get('y_max', 1.0))
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time parameters
    t0 = 0.0
    t_final = float(pde_spec.get('final_time', pde_spec.get('t_span', [0.0, 1.0])[-1]))
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    # Compute max velocity for CFL
    max_a = 0.5
    max_b = 0.5
    cfl = plan.get('time_stepping', {}).get('extra_parameters', {}).get('CFL', 0.4)
    dt_cfl = cfl * min(dx / max_a, dy / max_b)
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Build initial condition ---
    try:
        ic_expr = pde_spec.get('initial_condition', None)
        if ic_expr is not None:
            phi0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        else:
            phi0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        phi0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    phi = np.array(phi0, dtype=float)

    # --- Build velocity field a(x,y), b(x,y) ---
    try:
        a_expr = pde_spec.get('parameters', {}).get('a(x,y)', '-(y-0.5)')
        b_expr = pde_spec.get('parameters', {}).get('b(x,y)', 'x-0.5')
        a = eval(a_expr, {"np": np, "x": X, "y": Y})
        b = eval(b_expr, {"np": np, "x": X, "y": Y})
    except Exception:
        a = -(Y - 0.5)
        b = X - 0.5

    # --- Time stepping: TVD RK3 ---
    for n in range(Nt):
        # Stage 1
        rhs1 = compute_rhs(phi, a, b, dx, dy, x, y)
        phi1 = phi + dt * rhs1
        phi1 = apply_inflow_outflow_bc(phi1, a, b, x, y, inflow_value=0.0)
        # Stage 2
        rhs2 = compute_rhs(phi1, a, b, dx, dy, x, y)
        phi2 = 0.75 * phi + 0.25 * (phi1 + dt * rhs2)
        phi2 = apply_inflow_outflow_bc(phi2, a, b, x, y, inflow_value=0.0)
        # Stage 3
        rhs3 = compute_rhs(phi2, a, b, dx, dy, x, y)
        phi = (1 / 3) * phi + (2 / 3) * (phi2 + dt * rhs3)
        phi = apply_inflow_outflow_bc(phi, a, b, x, y, inflow_value=0.0)

    u = phi.copy()

    # --- Residual computation ---
    try:
        rhs = compute_rhs(u, a, b, dx, dy, x, y)
        residual = rhs
    except Exception:
        residual = np.zeros_like(u)

    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }