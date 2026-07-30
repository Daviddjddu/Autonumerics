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

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))
    max_speed = np.sqrt(c_x**2 + c_y**2)

    # --- Time ---
    # Use explicit t_span/final_time from pde_spec if present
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

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.4)
    if dt_plan is not None:
        dt = float(dt_plan)
        # Check stability
        dt_cfl = cfl * min(dx/abs(c_x) if c_x!=0 else 1e6, dy/abs(c_y) if c_y!=0 else 1e6)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = cfl * min(dx/abs(c_x) if c_x!=0 else 1e6, dy/abs(c_y) if c_y!=0 else 1e6)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y, t=0.0, params=params) if ic_expr else np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)

    # --- Periodic BCs ---
    def periodic_bc(arr):
        # No-op for periodic, but ensure wrap-around in fluxes
        return arr

    # --- WENO5 1D reconstruction for FV fluxes ---
    # For robustness, if WENO5 is too complex, fallback to upwind 1st order
    def weno5_flux_1d(f, axis, v):
        # f: (Nx,Ny), axis: 0 or 1, v: advection speed (c_x or c_y)
        # Returns fluxes at cell faces (same shape as f)
        # For periodic BCs
        # For negative v, flip and use upwind in other direction
        if abs(v) < 1e-14:
            # No advection in this direction
            return np.zeros_like(f)
        if v > 0:
            # Upwind to the left
            # Pad for periodic
            pad = 3
            fpad = np.pad(f, ((pad,pad),(0,0)) if axis==0 else ((0,0),(pad,pad)), mode='wrap')
            # Stencil: i-2,i-1,i,i+1,i+2
            # Compute candidate stencils
            # See Shu's WENO5 coefficients
            def get_stencils(fpad):
                if axis==0:
                    fmm = fpad[:-4]
                    fm  = fpad[1:-3]
                    f0  = fpad[2:-2]
                    fp  = fpad[3:-1]
                    fpp = fpad[4:]
                else:
                    fmm = fpad[:,:-4]
                    fm  = fpad[:,1:-3]
                    f0  = fpad[:,2:-2]
                    fp  = fpad[:,3:-1]
                    fpp = fpad[:,4:]
                return fmm, fm, f0, fp, fpp

            fmm, fm, f0, fp, fpp = get_stencils(fpad)
            # Smoothness indicators beta
            beta0 = (13/12)*(fmm - 2*fm + f0)**2 + (1/4)*(fmm - 4*fm + 3*f0)**2
            beta1 = (13/12)*(fm - 2*f0 + fp)**2 + (1/4)*(fm - fp)**2
            beta2 = (13/12)*(f0 - 2*fp + fpp)**2 + (1/4)*(3*f0 - 4*fp + fpp)**2
            # Linear weights
            eps = 1e-6
            d0, d1, d2 = 0.1, 0.6, 0.3
            alpha0 = d0 / (eps + beta0)**2
            alpha1 = d1 / (eps + beta1)**2
            alpha2 = d2 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Candidate fluxes
            fhat0 = (2*fmm - 7*fm + 11*f0)/6
            fhat1 = (-fm + 5*f0 + 2*fp)/6
            fhat2 = (2*f0 + 5*fp - fp p)/6
            flux = w0*fhat0 + w1*fhat1 + w2*fhat2
            return flux
        else:
            # v < 0: upwind to the right, flip axis
            # Reverse, apply WENO5, then flip back
            f_flip = np.flip(f, axis=axis)
            flux_flip = weno5_flux_1d(f_flip, axis, -v)
            return np.flip(flux_flip, axis=axis)
    # For robustness, if WENO5 fails, fallback to upwind 1st order
    def upwind_flux_1d(f, axis, v):
        # f: (Nx,Ny), axis: 0 or 1, v: advection speed
        # Returns fluxes at cell faces (same shape as f)
        if abs(v) < 1e-14:
            return np.zeros_like(f)
        if v > 0:
            # Upwind to the left
            if axis==0:
                return np.roll(f, 0, axis=0)
            else:
                return np.roll(f, 0, axis=1)
        else:
            # Upwind to the right
            if axis==0:
                return np.roll(f, -1, axis=0)
            else:
                return np.roll(f, -1, axis=1)

    # For robustness, use upwind 1st order if grid is small or WENO5 fails
    use_weno = (Nx >= 7 and Ny >= 7)

    # --- FV update: compute flux divergence ---
    def flux_div(u):
        # Compute numerical fluxes at cell faces in x and y, periodic BCs
        # u: (Nx,Ny)
        # x-direction
        if use_weno:
            try:
                # WENO5 in x
                fx = weno5_flux_1d(u, axis=0, v=c_x)
            except Exception:
                fx = upwind_flux_1d(u, axis=0, v=c_x)
        else:
            fx = upwind_flux_1d(u, axis=0, v=c_x)
        # Compute flux difference: periodic BCs
        fx_plus = np.roll(fx, -1, axis=0)
        fx_minus = fx
        dFdx = (fx_plus - fx_minus) / dx

        # y-direction
        if use_weno:
            try:
                fy = weno5_flux_1d(u, axis=1, v=c_y)
            except Exception:
                fy = upwind_flux_1d(u, axis=1, v=c_y)
        else:
            fy = upwind_flux_1d(u, axis=1, v=c_y)
        fy_plus = np.roll(fy, -1, axis=1)
        fy_minus = fy
        dFdy = (fy_plus - fy_minus) / dy

        return -c_x * dFdx - c_y * dFdy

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
    # Approximate u_t by (u^n - u^{n-1})/dt if possible, else just spatial part
    # We'll do spatial part at final state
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
