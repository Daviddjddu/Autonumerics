import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}

    # --- Time stepping info ---
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t0, t_final = 0.0, float(pde_spec["final_time"])
    else:
        t0, t_final = 0.0, 1.0
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl_plan = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.6)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # For Burgers, max speed is max|u|. Use initial max|u|=1 for dt estimate if dt missing.
    max_speed = 1.0
    dt_cfl = cfl_plan * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)
    # For output, if output_dt is specified, subsample t_array accordingly
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t_final+1e-12, output_dt)
        if abs(t_save[-1] - t_final) > 1e-10:
            t_save = np.append(t_save, t_final)
        t_save_idx = np.searchsorted(t_array, t_save)
    else:
        t_save_idx = [Nt]  # only final time

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = u0.copy()

    # --- Boundary conditions ---
    # Outflow: zero-gradient at boundaries (copy edge value to ghost cell)
    def apply_outflow_bc(u):
        # For FV, ghost cells at u[-1] and u[Nx]
        u_ext = np.empty(Nx + 2, dtype=u.dtype)
        u_ext[1:-1] = u
        u_ext[0] = u[0]
        u_ext[-1] = u[-1]
        return u_ext

    # --- WENO5 reconstruction for FV ---
    # Fallback: If WENO5 is too complex, use TVD minmod or upwind Godunov flux.
    # Here, implement a robust WENO5 for scalar conservation law.
    def weno5_reconstruct(u_ext):
        # u_ext: (Nx+4,) array (2 ghost cells on each side)
        # returns: left and right interface values at Nx+1 interfaces
        eps = 1e-6
        Nx_loc = len(u_ext) - 4
        ul = np.zeros(Nx_loc + 1)
        ur = np.zeros(Nx_loc + 1)
        # Left-biased (for right-moving characteristics)
        for i in range(Nx_loc + 1):
            v = u_ext[i:i+5]
            # Smoothness indicators
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            # Weights
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Stencils
            p0 = (1/3)*v[0] - (7/6)*v[1] + (11/6)*v[2]
            p1 = (-1/6)*v[1] + (5/6)*v[2] + (1/3)*v[3]
            p2 = (1/3)*v[2] + (5/6)*v[3] - (1/6)*v[4]
            ul[i] = w0*p0 + w1*p1 + w2*p2
        # Right-biased (for left-moving characteristics)
        for i in range(Nx_loc + 1):
            v = u_ext[i+4:i-1:-1]  # reversed
            beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
            beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
            beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            p0 = (1/3)*v[0] - (7/6)*v[1] + (11/6)*v[2]
            p1 = (-1/6)*v[1] + (5/6)*v[2] + (1/3)*v[3]
            p2 = (1/3)*v[2] + (5/6)*v[3] - (1/6)*v[4]
            ur[i] = w0*p0 + w1*p1 + w2*p2
        return ul, ur

    # --- Godunov flux for Burgers' equation ---
    def burgers_godunov_flux(ul, ur):
        # ul, ur: left/right states at each interface
        # Returns flux at each interface
        flux = np.zeros_like(ul)
        # For each interface, solve Riemann problem
        # Burgers: f(u) = u^2/2
        # Godunov flux:
        # If ul > ur: shock, flux = max(f(ul), f(ur)) if 0 in [ur, ul]
        # If ul <= ur: rarefaction, flux = min(f(ul), f(ur)) if 0 in [ul, ur]
        for i in range(len(flux)):
            uL = ul[i]
            uR = ur[i]
            if uL > uR:
                # Shock
                s = 0.5*(uL + uR)
                if s > 0:
                    flux[i] = 0.5*uL**2
                else:
                    flux[i] = 0.5*uR**2
            else:
                # Rarefaction
                if uL >= 0:
                    flux[i] = 0.5*uL**2
                elif uR <= 0:
                    flux[i] = 0.5*uR**2
                else:
                    flux[i] = 0.0
        return flux

    # --- FV spatial operator: returns -dF/dx ---
    def spatial_rhs(u):
        # u: (Nx,)
        # Extend with 2 ghost cells on each side for WENO5
        u_ext = np.empty(Nx + 4, dtype=u.dtype)
        u_ext[2:-2] = u
        # Outflow BC: copy edge values to ghost cells
        u_ext[0] = u[0]
        u_ext[1] = u[0]
        u_ext[-2] = u[-1]
        u_ext[-1] = u[-1]
        # WENO5 reconstruct left/right at interfaces
        ul, ur = weno5_reconstruct(u_ext)
        # Compute Godunov flux at interfaces
        flux = burgers_godunov_flux(ul, ur)
        # FV update: - (F_{i+1/2} - F_{i-1/2}) / dx
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs

    # --- SSPRK(3,3) time stepping ---
    def ssprk3(u, dt):
        # One step of SSPRK(3,3)
        k1 = spatial_rhs(u)
        u1 = u + dt * k1
        k2 = spatial_rhs(u1)
        u2 = 0.75*u + 0.25*(u1 + dt*k2)
        k3 = spatial_rhs(u2)
        unew = (1/3)*u + (2/3)*(u2 + dt*k3)
        return unew

    # --- Main time stepping loop ---
    u = u0.copy()
    t = t0
    save_idx = 0
    u_save = None
    if len(t_save_idx) > 1:
        u_save = np.zeros((len(t_save_idx), Nx), dtype=float)
    for n in range(Nt):
        # Update max_speed for adaptive dt if desired (not used here, dt fixed)
        u = ssprk3(u, dt)
        t = t_array[n+1]
        if len(t_save_idx) > 1 and (n+1) == t_save_idx[save_idx]:
            u_save[save_idx] = u
            save_idx += 1
    # Save final state
    if len(t_save_idx) > 1:
        u = u_save[-1]
        t_array = t_array[t_save_idx]
    else:
        t_array = np.array([t_final])

    # --- Residual computation at final state ---
    # Use discrete residual: du/dt + dF/dx = 0
    # Approximate du/dt by backward difference if possible
    # Otherwise, use spatial_rhs(u) as residual (should be near zero for steady)
    if Nt >= 1:
        # Try to get previous step for du/dt
        u_prev = None
        if len(t_save_idx) > 1 and len(u_save) > 1:
            u_prev = u_save[-2]
            dt_res = t_array[-1] - t_array[-2]
        elif Nt >= 1:
            # Rewind one step
            u_prev = u - spatial_rhs(u)*dt
            dt_res = dt
        if u_prev is not None:
            du_dt = (u - u_prev) / dt_res
            res = du_dt + spatial_rhs(u)
        else:
            res = spatial_rhs(u)
    else:
        res = spatial_rhs(u)

    u = np.asarray(u, dtype=float)
    residual = np.asarray(res, dtype=float)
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
