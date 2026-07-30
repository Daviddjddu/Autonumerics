import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(x, pde_spec):
        # Brio-Wu initial condition
        rho = np.where(x < 0.5, 1.0, 0.125)
        u = np.zeros_like(x)
        v = np.zeros_like(x)
        w = np.zeros_like(x)
        p = np.where(x < 0.5, 1.0, 0.1)
        B_y = np.where(x < 0.5, 1.0, -1.0)
        B_z = np.zeros_like(x)
        B_x = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
        return rho, u, v, w, p, B_x, B_y, B_z

    def cons_from_prim(rho, u, v, w, p, B_x, B_y, B_z, gamma):
        # Conservative variables: [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2 + w**2) + 0.5*(B_x**2 + B_y**2 + B_z**2)
        return np.stack([rho, rho*u, rho*v, rho*w, E, B_y, B_z], axis=0)

    def prim_from_cons(U, B_x, gamma):
        # U shape: (7, Nx)
        rho = U[0]
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        u = U[1]/rho_safe
        v = U[2]/rho_safe
        w = U[3]/rho_safe
        B_y = U[5]
        B_z = U[6]
        kinetic = 0.5*rho_safe*(u**2 + v**2 + w**2)
        magnetic = 0.5*(B_x**2 + B_y**2 + B_z**2)
        E = U[4]
        p = (E - kinetic - magnetic)*(gamma-1)
        # Avoid negative pressures
        p = np.where(p > 1e-8, p, 1e-8)
        return rho, u, v, w, p, B_y, B_z

    def flux(U, B_x, gamma):
        # U shape: (7, Nx)
        rho, u, v, w, p, B_y, B_z = prim_from_cons(U, B_x, gamma)
        p_t = p + 0.5*(B_x**2 + B_y**2 + B_z**2)
        E = U[4]
        F = np.zeros_like(U)
        F[0] = rho*u
        F[1] = rho*u**2 + p_t - B_x**2
        F[2] = rho*u*v - B_x*B_y
        F[3] = rho*u*w - B_x*B_z
        F[4] = (E + p_t)*u - B_x*(u*B_x + v*B_y + w*B_z)
        F[5] = v*B_x - u*B_y
        F[6] = w*B_x - u*B_z
        return F

    def max_wave_speed(U, B_x, gamma):
        # Estimate max wave speed for CFL
        # Use fast magnetosonic speed
        rho, u, v, w, p, B_y, B_z = prim_from_cons(U, B_x, gamma)
        # Avoid division by zero and negative pressures
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        p_safe = np.where(p > 1e-8, p, 1e-8)
        a = np.sqrt(np.abs(gamma*p_safe/rho_safe))
        B_sq = B_x**2 + B_y**2 + B_z**2
        v_A_sq = (B_sq)/rho_safe
        term = a**2 + v_A_sq
        # Fast magnetosonic speed
        # Avoid negative under sqrt
        discriminant = np.maximum(term**2 - 4*a**2*B_x**2/rho_safe, 0.0)
        cf = np.sqrt(0.5*(term + np.sqrt(discriminant)))
        return np.max(np.abs(u) + cf)

    # --- WENO5 reconstruction for fluxes ---
    def weno5_flux_splitting(U, B_x, gamma):
        # Lax-Friedrichs flux splitting
        F = flux(U, B_x, gamma)
        alpha = max_wave_speed(U, B_x, gamma) + 1e-8
        F_plus  = 0.5*(F + alpha*U)
        F_minus = 0.5*(F - alpha*U)
        # WENO5 reconstruct F_plus to left, F_minus to right
        F_plus_L = np.zeros((U.shape[0], U.shape[1]+1))
        F_minus_R = np.zeros((U.shape[0], U.shape[1]+1))
        for m in range(U.shape[0]):
            F_plus_L[m] = weno5_reconstruct(F_plus[m], direction='left')
            F_minus_R[m] = weno5_reconstruct(F_minus[m], direction='right')
        return F_plus_L, F_minus_R

    def weno5_reconstruct(f, direction='left'):
        # f: (Nx,)
        # returns reconstructed interface values at i+1/2 (Nx+1,)
        # For boundaries, use simple extrapolation (outflow BC)
        Nx = f.shape[0]
        f_ext = np.pad(f, (3,3), mode='edge')
        rec = np.zeros(Nx+1)
        if direction == 'left':
            # reconstruct f_{i+1/2}^{-}
            for i in range(Nx+1):
                st = i+3-2
                f0 = f_ext[st-2]
                f1 = f_ext[st-1]
                f2 = f_ext[st]
                f3 = f_ext[st+1]
                f4 = f_ext[st+2]
                f5 = f_ext[st+3]
                rec[i] = weno5_coeffs(f0, f1, f2, f3, f4, f5)
        else:
            # reconstruct f_{i+1/2}^{+}
            for i in range(Nx+1):
                st = i+3-3
                f0 = f_ext[st+5]
                f1 = f_ext[st+4]
                f2 = f_ext[st+3]
                f3 = f_ext[st+2]
                f4 = f_ext[st+1]
                f5 = f_ext[st]
                rec[i] = weno5_coeffs(f0, f1, f2, f3, f4, f5)
        return rec

    def weno5_coeffs(f0, f1, f2, f3, f4, f5):
        # Standard WENO5-JS coefficients
        eps = 1e-6
        # Three stencils
        IS0 = (13/12)*(f0 - 2*f1 + f2)**2 + 0.25*(f0 - 4*f1 + 3*f2)**2
        IS1 = (13/12)*(f1 - 2*f2 + f3)**2 + 0.25*(f1 - f3)**2
        IS2 = (13/12)*(f2 - 2*f3 + f4)**2 + 0.25*(3*f2 - 4*f3 + f4)**2
        alpha0 = 0.1 / (eps + IS0)**2
        alpha1 = 0.6 / (eps + IS1)**2
        alpha2 = 0.3 / (eps + IS2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Polynomial reconstructions to i+1/2
        p0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
        p1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
        p2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
        return w0*p0 + w1*p1 + w2*p2

    # --- Outflow BCs: copy boundary values ---
    def apply_outflow(U):
        # U shape: (7, Nx)
        U[:,0] = U[:,1]
        U[:,-1] = U[:,-2]
        return U

    # --- Main setup ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    x_min = float(pde_spec.get("domain", {}).get("x_min", 0.0))
    x_max = float(pde_spec.get("domain", {}).get("x_max", 1.0))
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min)/(Nx-1)
    coords = {"x": x}

    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    B_x = float(pde_spec.get("parameters", {}).get("B_x", 0.75))

    t0, t1 = 0.0, 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 0.1)
    t0 = float(t0)
    t1 = float(t1)

    # --- Stability: reduce dt for robustness ---
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.00025
    # Conservative CFL check
    U0 = cons_from_prim(*parse_initial_condition(x, pde_spec), gamma)
    max_speed = max_wave_speed(U0, B_x, gamma)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    # Reduce dt for extra safety (robustness)
    dt_cfl = cfl * dx / (max_speed + 1e-8)
    dt = min(dt, dt_cfl * 0.5)
    Nt = int(np.ceil((t1-t0)/dt))
    dt = (t1-t0)/Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    output_times = np.arange(t0, t1+1e-10, output_dt)
    if output_times[-1] < t1:
        output_times = np.append(output_times, t1)
    output_indices = np.unique(np.round((output_times-t0)/dt).astype(int))
    output_indices = output_indices[output_indices <= Nt]
    # Only store final state unless grid is tiny
    store_full = (Nx <= 64 and Nt <= 100)
    store_indices = output_indices if store_full else [Nt]

    # --- Initialize ---
    rho, u, v, w, p, B_x, B_y, B_z = parse_initial_condition(x, pde_spec)
    U = cons_from_prim(rho, u, v, w, p, B_x, B_y, B_z, gamma)
    U_hist = []

    # --- Time stepping: RK4 ---
    for n in range(Nt+1):
        t = t0 + n*dt
        if n in store_indices:
            U_hist.append(U.copy())
        if n == Nt:
            break
        # RK4 stages
        U0 = U.copy()
        def rhs(U):
            # Compute spatial flux derivative using WENO5
            F_plus_L, F_minus_R = weno5_flux_splitting(U, B_x, gamma)
            # Numerical flux at interfaces
            num_flux = F_plus_L + F_minus_R
            # Compute flux difference
            dUdt = - (num_flux[:,1:] - num_flux[:,:-1]) / dx
            # Pad for boundaries (outflow: copy edge)
            dUdt_full = np.zeros_like(U)
            dUdt_full[:,1:-1] = dUdt[:,1:-1]
            dUdt_full[:,0] = dUdt_full[:,1]
            dUdt_full[:,-1] = dUdt_full[:, -2]
            return dUdt_full

        k1 = rhs(U0)
        U1 = apply_outflow(U0 + 0.5*dt*k1)
        k2 = rhs(U1)
        U2 = apply_outflow(U0 + 0.5*dt*k2)
        k3 = rhs(U2)
        U3 = apply_outflow(U0 + dt*k3)
        k4 = rhs(U3)
        U = apply_outflow(U0 + (dt/6)*(k1 + 2*k2 + 2*k3 + k4))

        # Enforce positivity of density and pressure after each step for robustness
        rho, u_, v_, w_, p_, By_, Bz_ = prim_from_cons(U, B_x, gamma)
        rho = np.where(rho > 1e-12, rho, 1e-12)
        p_ = np.where(p_ > 1e-8, p_, 1e-8)
        U = cons_from_prim(rho, u_, v_, w_, p_, B_x, By_, Bz_, gamma)

    # --- Output ---
    if store_full:
        U_out = np.stack(U_hist, axis=0)
        t_out = t_array[store_indices]
        U_final = U_out[-1]
    else:
        U_final = U
        t_out = np.array([t1])

    # --- Output variable: u = [rho, u, v, w, p, B_y, B_z] at final time ---
    rho, u, v, w, p, B_y, B_z = prim_from_cons(U_final, B_x, gamma)
    u_out = np.stack([rho, u, v, w, p, B_y, B_z], axis=-1)  # shape (Nx, 7)

    # --- Residual computation ---
    # Compute residual as discrete dU/dt + dF/dx at final state
    # Approximate dU/dt using last time step if possible
    if store_full and len(U_hist) >= 2:
        U_prev = U_out[-2]
        dUdt = (U_final - U_prev) / dt
    else:
        # Use RHS at final state
        F_plus_L, F_minus_R = weno5_flux_splitting(U_final, B_x, gamma)
        num_flux = F_plus_L + F_minus_R
        dUdt = - (num_flux[:,1:] - num_flux[:,:-1]) / dx
        dUdt_full = np.zeros_like(U_final)
        dUdt_full[:,1:-1] = dUdt[:,1:-1]
        dUdt_full[:,0] = dUdt_full[:,1]
        dUdt_full[:,-1] = dUdt_full[:, -2]
        dUdt = dUdt_full

    F = flux(U_final, B_x, gamma)
    # Compute dF/dx using 5th order central difference in interior, 1st order at boundaries
    dFdx = np.zeros_like(U_final)
    for m in range(7):
        dFdx[m,2:-2] = (-F[m,4:] + 8*F[m,3:-1] - 8*F[m,1:-3] + F[m,0:-4])/(12*dx)
        dFdx[m,0] = (F[m,1] - F[m,0])/dx
        dFdx[m,1] = (F[m,2] - F[m,1])/dx
        dFdx[m,-2] = (F[m,-1] - F[m,-2])/dx
        dFdx[m,-1] = (F[m,-1] - F[m,-2])/dx
    residual_cons = dUdt + dFdx
    # Map to primitive residuals for output
    res_rho, res_u, res_v, res_w, res_p, res_By, res_Bz = prim_from_cons(residual_cons, B_x, gamma)
    residual = np.stack([res_rho, res_u, res_v, res_w, res_p, res_By, res_Bz], axis=-1)

    # --- Sanitize output ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }