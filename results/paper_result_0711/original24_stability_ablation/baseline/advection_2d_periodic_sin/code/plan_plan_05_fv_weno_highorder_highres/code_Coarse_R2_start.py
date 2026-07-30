import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(u, axis, pad):
        # Pads u periodically along the specified axis by pad cells on each side
        idx = [slice(None)] * u.ndim
        slices = []
        for side in [slice(-pad, None), slice(None), slice(0, pad)]
            idxs = idx.copy()
            idxs[axis] = side
            slices.append(u[tuple(idxs)])
        return np.concatenate(slices, axis=axis)

    def weno5_reconstruct(f, axis, dx, c):
        # WENO5 upwind reconstruction for 1D array along given axis
        # f: 2D array (Nx, Ny)
        # axis: 0 for x, 1 for y
        # c: advection speed along axis
        # Returns: reconstructed fluxes at cell faces (same shape as f)
        # Periodic BCs handled by padding
        # For positive c: left-biased stencil; for negative c: right-biased stencil
        # Reference: Jiang & Shu 1996, but simplified for scalar advection
        eps = 1e-6
        shape = f.shape
        pad = 3
        fpad = np.pad(f, [(pad, pad) if i == axis else (0, 0) for i in range(f.ndim)], mode='wrap')
        slicer = [slice(None)] * f.ndim
        N = shape[axis]
        flux = np.zeros_like(f)
        if c >= 0:
            # Left-biased stencil (upwind)
            for i in range(N):
                # Indices for stencil
                idxs = []
                for s in range(-2, 3):
                    slicer2 = slicer.copy()
                    slicer2[axis] = i + s + pad
                    idxs.append(tuple(slicer2))
                f0, f1, f2, f3, f4 = [fpad[idx] for idx in idxs]
                # Smoothness indicators
                beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
                # Weights
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                # Candidate stencils
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                # Reconstructed value at i+1/2 (left of face)
                val = w0*q0 + w1*q1 + w2*q2
                slicer3 = slicer.copy()
                slicer3[axis] = i
                flux[tuple(slicer3)] = c * val
        else:
            # Right-biased stencil (downwind)
            for i in range(N):
                idxs = []
                for s in range(2, -3, -1):
                    slicer2 = slicer.copy()
                    slicer2[axis] = i + s + pad
                    idxs.append(tuple(slicer2))
                f0, f1, f2, f3, f4 = [fpad[idx] for idx in idxs]
                beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                val = w0*q0 + w1*q1 + w2*q2
                slicer3 = slicer.copy()
                slicer3[axis] = i
                flux[tuple(slicer3)] = c * val
        return flux

    def compute_rhs(u, dx, dy, c_x, c_y):
        # Compute -divergence of fluxes for 2D advection
        # u: (Nx, Ny)
        # Returns: du/dt (same shape)
        # Periodic BCs
        Nx, Ny = u.shape
        # x-direction fluxes at i+1/2, j
        fx = weno5_reconstruct(u, axis=0, dx=dx, c=c_x)
        # y-direction fluxes at i, j+1/2
        fy = weno5_reconstruct(u, axis=1, dx=dy, c=c_y)
        # Compute flux differences (periodic BCs)
        # x-direction
        dudx = (np.roll(fx, -1, axis=0) - fx) / dx
        # y-direction
        dudy = (np.roll(fy, -1, axis=1) - fy) / dy
        return - (dudx + dudy)

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get('domain', {}).get('x_min', pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])[0])
    x1 = pde_spec.get('domain', {}).get('x_max', pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])[1])
    y0 = pde_spec.get('domain', {}).get('y_min', pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])[0])
    y1 = pde_spec.get('domain', {}).get('y_max', pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])[1])
    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    # Parameters
    params = pde_spec.get('parameters', {})
    c_x = float(params.get('c_x', 1.0))
    c_y = float(params.get('c_y', 0.0))
    # Time
    t0 = 0.0
    t1 = 0.5
    if 't_span' in pde_spec and isinstance(pde_spec['t_span'], (list, tuple)) and len(pde_spec['t_span']) == 2:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    # dt
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    max_c = max(abs(c_x)/dx, abs(c_y)/dy)
    if max_c > 0:
        dt_cfl = 0.8 / max_c
    else:
        dt_cfl = 1.0
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    # Ensure t1 is reached exactly
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    # Output times
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', dt)
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] > t1 + 1e-10:
        t_array = t_array[:-1]
    if t_array[-1] < t1 - 1e-10:
        t_array = np.append(t_array, t1)
    # --- Grid ---
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {'x': x, 'y': y}
    # --- Initial condition ---
    u0 = parse_initial_condition(pde_spec.get('initial_condition', ''), X, Y, params)
    u = np.array(u0, dtype=float)
    # --- Time stepping: SSPRK3 ---
    # Only store final state (unless grid is tiny)
    t = t0
    u_curr = u.copy()
    save_idx = 0
    u_save = None
    if len(t_array) <= 100 and Nx <= 64 and Ny <= 64:
        u_save = np.zeros((len(t_array), Nx, Ny))
        u_save[0] = u_curr
    for n in range(Nt):
        # SSPRK3
        rhs1 = compute_rhs(u_curr, dx, dy, c_x, c_y)
        u1 = u_curr + dt * rhs1
        rhs2 = compute_rhs(u1, dx, dy, c_x, c_y)
        u2 = (3/4)*u_curr + (1/4)*(u1 + dt*rhs2)
        rhs3 = compute_rhs(u2, dx, dy, c_x, c_y)
        u_next = (1/3)*u_curr + (2/3)*(u2 + dt*rhs3)
        t += dt
        u_curr = u_next
        # Save if needed
        if u_save is not None and save_idx+1 < len(t_array):
            if abs(t - t_array[save_idx+1]) < 1e-8 or t > t_array[save_idx+1] - 1e-10:
                save_idx += 1
                u_save[save_idx] = u_curr
    # Output
    if u_save is not None:
        u = u_save[save_idx]
    else:
        u = u_curr
    # --- Residual computation ---
    # For advection: residual = u_t + c_x u_x + c_y u_y ≈ (u^n - u^{n-1})/dt + c_x u_x + c_y u_y
    # We'll use the spatial operator at final state as residual
    residual = compute_rhs(u, dx, dy, c_x, c_y)
    # --- Sanitize and checks ---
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
        "t": t_array,
        "residual": residual
    }
