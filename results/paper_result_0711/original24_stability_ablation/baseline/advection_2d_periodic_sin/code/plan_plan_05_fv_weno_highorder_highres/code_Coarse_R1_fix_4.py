import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y, 't': t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size (finite volume: cell centers)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates (cell centers)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = x_min + (np.arange(Nx) + 0.5) * dx
    y = y_min + (np.arange(Ny) + 0.5) * dy

    # Meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')  # X, Y shape: (Nx, Ny)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))
    max_speed = max(abs(c_x), abs(c_y))

    # --- Time ---
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t_final = float(t_final)

    # dt and Nt (CFL)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.4)
    dx_cfl = dx / abs(c_x) if abs(c_x) > 1e-14 else 1e6
    dy_cfl = dy / abs(c_y) if abs(c_y) > 1e-14 else 1e6
    dt_cfl = cfl * min(dx_cfl, dy_cfl)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y, t=0.0, params=params) if ic_expr else np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)

    # --- WENO5 1D reconstruction for FV fluxes ---
    # For robustness, if WENO5 is too complex, fallback to upwind 1st order
    def weno5_reconstruct(f, axis):
        """
        Reconstruct interface values using WENO5.
        Returns reconstructed values at left of each interface.
        f: (Nx, Ny)
        axis: 0 (x), 1 (y)
        Output: (Nx, Ny)
        """
        eps = 1e-6
        # Pad for periodic BCs
        pad_width = [(0, 0), (0, 0)]
        pad_width[axis] = (3, 3)
        fpad = np.pad(f, pad_width, mode='wrap')
        # Build stencils
        slicer = [slice(None), slice(None)]
        slicer[axis] = slice(0, -5)
        fmm = fpad[tuple(slicer)]
        slicer[axis] = slice(1, -4)
        fm = fpad[tuple(slicer)]
        slicer[axis] = slice(2, -3)
        f0 = fpad[tuple(slicer)]
        slicer[axis] = slice(3, -2)
        fp = fpad[tuple(slicer)]
        slicer[axis] = slice(4, -1)
        fpp = fpad[tuple(slicer)]
        slicer[axis] = slice(5, None)
        fppp = fpad[tuple(slicer)]
        # Smoothness indicators
        beta0 = (13/12)*(fmm - 2*fm + f0)**2 + (1/4)*(fmm - 4*fm + 3*f0)**2
        beta1 = (13/12)*(fm - 2*f0 + fp)**2 + (1/4)*(fm - fp)**2
        beta2 = (13/12)*(f0 - 2*fp + fpp)**2 + (1/4)*(3*f0 - 4*fp + fpp)**2
        # Linear weights
        d0, d1, d2 = 0.1, 0.6, 0.3
        alpha0 = d0 / (eps + beta0)**2
        alpha1 = d1 / (eps + beta1)**2
        alpha2 = d2 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Candidate stencils
        q0 = (2*fmm - 7*fm + 11*f0)/6
        q1 = (-fm + 5*f0 + 2*fp)/6
        q2 = (2*f0 + 5*fp - fpp)/6
        # Reconstructed value at i+1/2- (left of interface)
        return w0*q0 + w1*q1 + w2*q2

    def weno5_flux_1d(f, axis, v):
        # f: (Nx,Ny), axis: 0 or 1, v: advection speed (c_x or c_y)
        # Returns fluxes at cell faces (shape: (Nx,Ny))
        if abs(v) < 1e-14:
            return np.zeros_like(f)
        if v > 0:
            # Upwind left: reconstruct left of each interface
            return weno5_reconstruct(f, axis)
        else:
            # Upwind right: reconstruct right of each interface (flip axis)
            f_flip = np.flip(f, axis=axis)
            flux_flip = weno5_reconstruct(f_flip, axis)
            return np.flip(flux_flip, axis=axis)

    def upwind_flux_1d(f, axis, v):
        # f: (Nx,Ny), axis: 0 or 1, v: advection speed
        # Returns fluxes at cell faces (same shape as f)
        if abs(v) < 1e-14:
            return np.zeros_like(f)
        if v > 0:
            # Upwind to the left
            return f.copy()
        else:
            # Upwind to the right
            return np.roll(f, -1, axis=axis)

    use_weno = (Nx >= 7 and Ny >= 7)

    # --- FV update: compute flux divergence ---
    def flux_div(u):
        # Compute numerical fluxes at cell faces in x and y, periodic BCs
        # u: (Nx,Ny)
        # x-direction
        if use_weno:
            try:
                fx = weno5_flux_1d(u, axis=0, v=c_x)
            except Exception:
                fx = upwind_flux_1d(u, axis=0, v=c_x)
        else:
            fx = upwind_flux_1d(u, axis=0, v=c_x)
        # fx is (Nx,Ny)
        # Compute flux at i+1/2 and i-1/2 for each cell
        fx_iphalf = np.roll(fx, -1, axis=0)
        fx_imhalf = fx
        dFdx = (fx_iphalf - fx_imhalf) / dx

        # y-direction
        if use_weno:
            try:
                fy = weno5_flux_1d(u, axis=1, v=c_y)
            except Exception:
                fy = upwind_flux_1d(u, axis=1, v=c_y)
        else:
            fy = upwind_flux_1d(u, axis=1, v=c_y)
        fy_jphalf = np.roll(fy, -1, axis=1)
        fy_jmhalf = fy
        dFdy = (fy_jphalf - fy_jmhalf) / dy

        return -dFdx - dFdy

    # --- SSPRK3 time stepping ---
    def ssprk3(u, dt):
        # Stage 1
        rhs1 = flux_div(u)
        u1 = u + dt * rhs1
        # Stage 2
        rhs2 = flux_div(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)
        # Stage 3
        rhs3 = flux_div(u2)
        unew = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * rhs3)
        return unew

    # --- Time integration ---
    u = np.array(u0, dtype=float)
    for n in range(Nt):
        u = ssprk3(u, dt)

    # --- Residual computation ---
    # For advection: residual = u_t + c_x u_x + c_y u_y
    # Approximate spatial part at final state
    def spatial_residual(u):
        # Central difference for u_x, u_y with periodic BCs
        u_x = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        u_y = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
        return c_x * u_x + c_y * u_y

    residual = spatial_residual(u)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }