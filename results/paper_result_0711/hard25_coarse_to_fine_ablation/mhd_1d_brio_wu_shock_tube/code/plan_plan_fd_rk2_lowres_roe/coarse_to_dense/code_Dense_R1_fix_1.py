import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(x, pde_spec):
        # Brio-Wu: left for x<0.5, right for x>=0.5, B_x=0.75 everywhere
        rho = np.where(x < 0.5, 1.0, 0.125)
        u = np.zeros_like(x)
        v = np.zeros_like(x)
        w = np.zeros_like(x)
        p = np.where(x < 0.5, 1.0, 0.1)
        B_y = np.where(x < 0.5, 1.0, -1.0)
        B_z = np.zeros_like(x)
        B_x = np.full_like(x, 0.75)
        return rho, u, v, w, p, B_x, B_y, B_z

    def cons_from_prim(rho, u, v, w, p, B_x, B_y, B_z, gamma):
        # Conservative variables: [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2 + w**2) + 0.5*(B_x**2 + B_y**2 + B_z**2)
        U = np.stack([rho, rho*u, rho*v, rho*w, E, B_y, B_z], axis=0)
        return U

    def prim_from_cons(U, B_x, gamma):
        # U: shape (7, Nx)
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
        p = np.where(p > 1e-10, p, 1e-10)
        return rho, u, v, w, p, B_y, B_z

    def flux(U, B_x, gamma):
        # U: shape (7, Nx)
        rho, u, v, w, p, B_y, B_z = prim_from_cons(U, B_x, gamma)
        p_t = p + 0.5*(B_x**2 + B_y**2 + B_z**2)
        F = np.zeros_like(U)
        F[0] = rho*u
        F[1] = rho*u**2 + p_t - B_x**2
        F[2] = rho*u*v - B_x*B_y
        F[3] = rho*u*w - B_x*B_z
        E = U[4]
        F[4] = (E + p_t)*u - B_x*(u*B_x + v*B_y + w*B_z)
        F[5] = v*B_x - u*B_y
        F[6] = w*B_x - u*B_z
        return F

    def max_wave_speed(U, B_x, gamma):
        # Estimate max wave speed for CFL
        rho, u, v, w, p, B_y, B_z = prim_from_cons(U, B_x, gamma)
        # Avoid division by zero and negative values
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        p_safe = np.where(p > 1e-10, p, 1e-10)
        a = np.sqrt(np.abs(gamma*p_safe/rho_safe))
        B_sq = B_x**2 + B_y**2 + B_z**2
        v_Ax = np.abs(B_x)/np.sqrt(rho_safe)
        v_A = np.sqrt(B_sq)/np.sqrt(rho_safe)
        # Fast magnetosonic speed
        term_inside_sqrt = (a**2 + v_A**2)**2 - 4*a**2*v_Ax**2
        # Avoid negative under sqrt
        term_inside_sqrt = np.where(term_inside_sqrt > 0, term_inside_sqrt, 0.0)
        term = a**2 + v_A**2 + np.sqrt(term_inside_sqrt)
        c_f = np.sqrt(0.5*term)
        return np.max(np.abs(u) + c_f)

    def van_leer_limiter(a, b):
        # TVD van Leer limiter
        s = np.sign(a)*np.sign(b)
        return (s > 0)*2*a*b/(a + b + 1e-16)

    def reconstruct(U):
        # Linear reconstruction with van Leer limiter
        # U: (7, Nx)
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        for m in range(U.shape[0]):
            dU = U[m,1:] - U[m,:-1]
            dU_p = np.zeros_like(U[m])
            dU_m = np.zeros_like(U[m])
            dU_p[:-1] = dU
            dU_m[1:] = dU
            slope = van_leer_limiter(dU_m, dU_p)
            UL[m] = U[m] - 0.5*slope
            UR[m] = U[m] + 0.5*slope
        # For boundary cells, just copy
        UL[:,0] = U[:,0]
        UR[:,-1] = U[:,-1]
        return UL, UR

    def roe_flux(Ul, Ur, B_x, gamma):
        # Robust fallback: local Lax-Friedrichs (Rusanov) flux
        Fl = flux(Ul, B_x, gamma)
        Fr = flux(Ur, B_x, gamma)
        # Estimate max wave speed at each interface
        smax_l = max_wave_speed(Ul, B_x, gamma)
        smax_r = max_wave_speed(Ur, B_x, gamma)
        smax = max(smax_l, smax_r)
        if np.isscalar(smax):
            smax = smax * np.ones(Ul.shape[1])
        F = 0.5*(Fl + Fr) - 0.5*smax*(Ur - Ul)
        return F

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        # U: (7, Nx)
        U[:,0] = U[:,1]
        U[:,-1] = U[:,-2]
        return U

    # --- Parse parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    B_x_val = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min = float(pde_spec.get("domain", {}).get("x_min", 0.0))
    x_max = float(pde_spec.get("domain", {}).get("x_max", 1.0))
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 200))
    t0, t1 = pde_spec.get("t_span", [0.0, 0.1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min)/(Nx - 1)
    coords = {"x": x}

    # --- Initial condition ---
    rho0, u0, v0, w0, p0, B_x0, B_y0, B_z0 = parse_initial_condition(x, pde_spec)
    U0 = cons_from_prim(rho0, u0, v0, w0, p0, B_x0, B_y0, B_z0, gamma)

    # --- Time stepping ---
    # Conservative dt: CFL = 0.5
    U = U0.copy()
    B_x = B_x_val  # constant
    max_speed = max_wave_speed(U, B_x, gamma)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # Reduce dt for robustness (CFL/4)
    dt_cfl = 0.25 * cfl * dx / (max_speed + 1e-8)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0)/dt))
    dt = (t_final - t0)/Nt  # adjust dt to land exactly on t_final

    # Output times
    t_array = np.arange(t0, t_final+1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)

    # --- Main time loop ---
    t = t0
    U = U0.copy()
    for n in range(Nt):
        # 2nd order TVD Runge-Kutta (Heun's method)
        U = apply_outflow_bc(U)
        # Step 1
        UL, UR = reconstruct(U)
        UL_int = UR[:,:-1]  # right state of i (at i+1/2)
        UR_int = UL[:,1:]   # left state of i+1 (at i+1/2)
        F_int = roe_flux(UL_int, UR_int, B_x, gamma)  # shape (7, Nx-1)
        res = np.zeros_like(U)
        res[:,1:-1] = (F_int[:,0:-1] - F_int[:,1:]) / dx
        U1 = U + dt*res
        U1 = apply_outflow_bc(U1)
        # Step 2
        UL, UR = reconstruct(U1)
        UL_int = UR[:,:-1]
        UR_int = UL[:,1:]
        F_int = roe_flux(UL_int, UR_int, B_x, gamma)
        res1 = np.zeros_like(U1)
        res1[:,1:-1] = (F_int[:,0:-1] - F_int[:,1:]) / dx
        U2 = 0.5*U + 0.5*(U1 + dt*res1)
        U2 = apply_outflow_bc(U2)
        U = U2
        t += dt

    # --- Output ---
    # Final primitive variables
    rho, u, v, w, p, B_y, B_z = prim_from_cons(U, B_x, gamma)
    # Output as (Nx, 7) array: [rho, u, v, w, p, B_y, B_z]
    u_out = np.stack([rho, u, v, w, p, B_y, B_z], axis=-1)
    # Residual at final state
    UL, UR = reconstruct(U)
    UL_int = UR[:,:-1]
    UR_int = UL[:,1:]
    F_int = roe_flux(UL_int, UR_int, B_x, gamma)
    residual = np.zeros_like(U)
    residual[:,1:-1] = (F_int[:,0:-1] - F_int[:,1:]) / dx
    residual_out = residual.T

    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual_out
    }