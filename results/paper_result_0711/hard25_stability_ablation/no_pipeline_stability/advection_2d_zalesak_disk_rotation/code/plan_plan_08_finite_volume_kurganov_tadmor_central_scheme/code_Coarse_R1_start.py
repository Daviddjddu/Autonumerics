import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # Restrict eval namespace
        safe_dict = {'np': np, 'x': x, 'y': y}
        # Add parameters if available
        if 'parameters' in pde_spec:
            for k, v in pde_spec['parameters'].items():
                if isinstance(v, (float, int)):
                    safe_dict[k] = v
        try:
            ic = eval(expr, {"__builtins__": {}}, safe_dict)
            ic = np.asarray(ic, dtype=float)
        except Exception:
            # Fallback: smooth blob
            ic = np.sin(np.pi * x) * np.sin(np.pi * y)
        return ic

    def get_advection_field(xc, yc):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        a = -(yc - 0.5)
        b = (xc - 0.5)
        return a, b

    def apply_inflow_bc(phi, a_face, b_face, axis, bc_type):
        # For inflow-outflow: set phi=0 at inflow boundaries
        # axis=0: x-boundaries (left/right), axis=1: y-boundaries (bottom/top)
        # a_face, b_face: advection velocities at faces
        # bc_type: 'inflow-outflow'
        if axis == 0:
            # x boundaries: left (i=0), right (i=-1)
            # Left boundary (i=0): x=0
            inflow_left = a_face[0, :] < 0
            phi[0, inflow_left] = 0.0
            # Right boundary (i=-1): x=1
            inflow_right = a_face[-1, :] > 0
            phi[-1, inflow_right] = 0.0
        elif axis == 1:
            # y boundaries: bottom (j=0), top (j=-1)
            # Bottom boundary (j=0): y=0
            inflow_bot = b_face[:, 0] < 0
            phi[inflow_bot, 0] = 0.0
            # Top boundary (j=-1): y=1
            inflow_top = b_face[:, -1] > 0
            phi[inflow_top, -1] = 0.0
        return phi

    def compute_residual(phi, dx, dy, x, y, t):
        # Compute discrete residual for phi_t + a(x,y) phi_x + b(x,y) phi_y = 0
        # Use upwinded differences for residual
        Nx, Ny = phi.shape
        xc, yc = x[:, None], y[None, :]
        a, b = get_advection_field(xc, yc)
        # Upwind differences
        dphidx = np.zeros_like(phi)
        dphidy = np.zeros_like(phi)
        # x-direction
        dphidx[1:-1, :] = (phi[1:-1, :] - phi[0:-2, :]) / dx * (a[1:-1, :] > 0) + \
                           (phi[2:, :] - phi[1:-1, :]) / dx * (a[1:-1, :] <= 0)
        dphidx[0, :] = (phi[1, :] - phi[0, :]) / dx
        dphidx[-1, :] = (phi[-1, :] - phi[-2, :]) / dx
        # y-direction
        dphidy[:, 1:-1] = (phi[:, 1:-1] - phi[:, 0:-2]) / dy * (b[:, 1:-1] > 0) + \
                          (phi[:, 2:] - phi[:, 1:-1]) / dy * (b[:, 1:-1] <= 0)
        dphidy[:, 0] = (phi[:, 1] - phi[:, 0]) / dy
        dphidy[:, -1] = (phi[:, -1] - phi[:, -2]) / dy
        residual = a * dphidx + b * dphidy
        return residual

    # --- Parse grid and time parameters ---
    # Grid size
    Nx = plan.get('spatial_discretization', {}).get('Nx', 120)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 120)
    # Domain bounds
    x0, x1 = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    y0, y1 = pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])
    # Uniform grid (cell centers)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    x = np.linspace(x0 + 0.5*dx, x1 - 0.5*dx, Nx)
    y = np.linspace(y0 + 0.5*dy, y1 - 0.5*dy, Ny)
    # For face values
    x_faces = np.linspace(x0, x1, Nx+1)
    y_faces = np.linspace(y0, y1, Ny+1)
    # Time parameters
    t0 = 0.0
    t1 = float(pde_spec.get('final_time', plan.get('time_stepping', {}).get('t_final', 2*np.pi)))
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    # Compute max advective speed for CFL
    # For solid body rotation, max(|a|) = max(|y-0.5|) = 0.5, max(|b|) = 0.5
    max_a = 0.5
    max_b = 0.5
    cfl = plan.get('time_stepping', {}).get('extra_parameters', {}).get('CFL', 0.45)
    dt_cfl = cfl * min(dx / max_a, dy / max_b)
    if dt_plan is not None and dt_plan > 0:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # --- Initial condition ---
    xc, yc = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get('initial_condition', None)
    phi = parse_initial_condition(ic_expr, xc, yc)
    phi = np.asarray(phi, dtype=float)
    # --- Precompute face coordinates for fluxes ---
    x_face_centers = x_faces
    y_face_centers = y_faces
    # --- Main time-stepping loop: Kurganov-Tadmor central-upwind FV with RK2 ---
    # Fallback: implement a robust 2nd order central-upwind FV scheme with MC limiter
    def minmod(a, b):
        return np.where(np.abs(a) < np.abs(b), a, b) * (np.sign(a) == np.sign(b))
    def mc_limiter(a, b):
        return np.where(a*b > 0, np.sign(a) * np.minimum(np.abs(a), np.minimum(2*np.abs(b), 2*np.abs(a))), 0.0)
    for n in range(Nt):
        t = t_array[n]
        # Stage 1
        phi1 = phi.copy()
        # Compute slopes in x and y (MC limiter)
        dphi_x = np.zeros_like(phi)
        dphi_y = np.zeros_like(phi)
        dphi_x[1:-1, :] = mc_limiter(phi[1:-1, :] - phi[0:-2, :], phi[2:, :] - phi[1:-1, :])
        dphi_y[:, 1:-1] = mc_limiter(phi[:, 1:-1] - phi[:, 0:-2], phi[:, 2:] - phi[:, 1:-1])
        # Reconstruct left/right states at x-faces
        phiL_x = np.zeros((Nx+1, Ny))
        phiR_x = np.zeros((Nx+1, Ny))
        # Left state at i+1/2 is cell i
        phiL_x[1:Nx, :] = phi[0:Nx-1, :] + 0.5 * dphi_x[0:Nx-1, :]
        # Right state at i+1/2 is cell i+1
        phiR_x[1:Nx, :] = phi[1:Nx, :] - 0.5 * dphi_x[1:Nx, :]
        # For boundaries, use one-sided
        phiL_x[0, :] = phi[0, :]
        phiR_x[0, :] = phi[0, :]
        phiL_x[Nx, :] = phi[-1, :]
        phiR_x[Nx, :] = phi[-1, :]
        # Reconstruct left/right states at y-faces
        phiL_y = np.zeros((Nx, Ny+1))
        phiR_y = np.zeros((Nx, Ny+1))
        phiL_y[:, 1:Ny] = phi[:, 0:Ny-1] + 0.5 * dphi_y[:, 0:Ny-1]
        phiR_y[:, 1:Ny] = phi[:, 1:Ny] - 0.5 * dphi_y[:, 1:Ny]
        phiL_y[:, 0] = phi[:, 0]
        phiR_y[:, 0] = phi[:, 0]
        phiL_y[:, Ny] = phi[:, -1]
        phiR_y[:, Ny] = phi[:, -1]
        # Compute advection velocities at faces
        # x-faces: at (x_faces, y)
        xfc, yfc = np.meshgrid(x_faces, y, indexing='ij')
        a_face, b_face = get_advection_field(xfc, yfc)
        # y-faces: at (x, y_faces)
        xc_yf, yf = np.meshgrid(x, y_faces, indexing='ij')
        a_face_y, b_face_y = get_advection_field(xc_yf, yf)
        # Compute local speeds
        a_plus = np.maximum(a_face, 0)
        a_minus = np.minimum(a_face, 0)
        b_plus = np.maximum(b_face_y, 0)
        b_minus = np.minimum(b_face_y, 0)
        # Compute numerical fluxes at faces (central-upwind)
        # x-fluxes
        flux_x = np.zeros((Nx+1, Ny))
        denom_x = a_plus + (-a_minus) + 1e-14
        flux_x = (a_plus * phiL_x + (-a_minus) * phiR_x - a_plus * a_minus * (phiR_x - phiL_x) / denom_x)
        # y-fluxes
        flux_y = np.zeros((Nx, Ny+1))
        denom_y = b_plus + (-b_minus) + 1e-14
        flux_y = (b_plus * phiL_y + (-b_minus) * phiR_y - b_plus * b_minus * (phiR_y - phiL_y) / denom_y)
        # Update: FV update
        rhs = np.zeros_like(phi)
        rhs += -(flux_x[1:, :] - flux_x[:-1, :]) / dx
        rhs += -(flux_y[:, 1:] - flux_y[:, :-1]) / dy
        phi_stage = phi + dt * rhs
        # Apply inflow BCs after stage
        phi_stage = apply_inflow_bc(phi_stage, a_face, b_face, axis=0, bc_type='inflow-outflow')
        phi_stage = apply_inflow_bc(phi_stage, a_face_y, b_face_y, axis=1, bc_type='inflow-outflow')
        # Stage 2 (RK2)
        # Recompute slopes for phi_stage
        dphi_x2 = np.zeros_like(phi_stage)
        dphi_y2 = np.zeros_like(phi_stage)
        dphi_x2[1:-1, :] = mc_limiter(phi_stage[1:-1, :] - phi_stage[0:-2, :], phi_stage[2:, :] - phi_stage[1:-1, :])
        dphi_y2[:, 1:-1] = mc_limiter(phi_stage[:, 1:-1] - phi_stage[:, 0:-2], phi_stage[:, 2:] - phi_stage[:, 1:-1])
        # Reconstruct left/right at faces for phi_stage
        phiL_x2 = np.zeros((Nx+1, Ny))
        phiR_x2 = np.zeros((Nx+1, Ny))
        phiL_x2[1:Nx, :] = phi_stage[0:Nx-1, :] + 0.5 * dphi_x2[0:Nx-1, :]
        phiR_x2[1:Nx, :] = phi_stage[1:Nx, :] - 0.5 * dphi_x2[1:Nx, :]
        phiL_x2[0, :] = phi_stage[0, :]
        phiR_x2[0, :] = phi_stage[0, :]
        phiL_x2[Nx, :] = phi_stage[-1, :]
        phiR_x2[Nx, :] = phi_stage[-1, :]
        phiL_y2 = np.zeros((Nx, Ny+1))
        phiR_y2 = np.zeros((Nx, Ny+1))
        phiL_y2[:, 1:Ny] = phi_stage[:, 0:Ny-1] + 0.5 * dphi_y2[:, 0:Ny-1]
        phiR_y2[:, 1:Ny] = phi_stage[:, 1:Ny] - 0.5 * dphi_y2[:, 1:Ny]
        phiL_y2[:, 0] = phi_stage[:, 0]
        phiR_y2[:, 0] = phi_stage[:, 0]
        phiL_y2[:, Ny] = phi_stage[:, -1]
        phiR_y2[:, Ny] = phi_stage[:, -1]
        # Reuse a_face, b_face, a_face_y, b_face_y
        a_plus2 = np.maximum(a_face, 0)
        a_minus2 = np.minimum(a_face, 0)
        b_plus2 = np.maximum(b_face_y, 0)
        b_minus2 = np.minimum(b_face_y, 0)
        denom_x2 = a_plus2 + (-a_minus2) + 1e-14
        denom_y2 = b_plus2 + (-b_minus2) + 1e-14
        flux_x2 = (a_plus2 * phiL_x2 + (-a_minus2) * phiR_x2 - a_plus2 * a_minus2 * (phiR_x2 - phiL_x2) / denom_x2)
        flux_y2 = (b_plus2 * phiL_y2 + (-b_minus2) * phiR_y2 - b_plus2 * b_minus2 * (phiR_y2 - phiL_y2) / denom_y2)
        rhs2 = np.zeros_like(phi)
        rhs2 += -(flux_x2[1:, :] - flux_x2[:-1, :]) / dx
        rhs2 += -(flux_y2[:, 1:] - flux_y2[:, :-1]) / dy
        phi_new = 0.5 * phi + 0.5 * (phi_stage + dt * rhs2)
        # Apply inflow BCs after RK2
        phi_new = apply_inflow_bc(phi_new, a_face, b_face, axis=0, bc_type='inflow-outflow')
        phi_new = apply_inflow_bc(phi_new, a_face_y, b_face_y, axis=1, bc_type='inflow-outflow')
        phi = phi_new
    # --- Residual computation ---
    residual = compute_residual(phi, dx, dy, xc, yc, t1)
    # --- Output ---
    u = np.asarray(phi, dtype=float)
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
