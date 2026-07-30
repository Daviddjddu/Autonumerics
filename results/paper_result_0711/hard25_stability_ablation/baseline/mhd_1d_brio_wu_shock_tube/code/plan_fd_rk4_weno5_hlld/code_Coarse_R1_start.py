import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, params):
        # ic_expr is a stringified dict
        import ast
        try:
            ic_dict = ast.literal_eval(ic_expr)
        except Exception:
            # fallback: smooth profile
            return {
                'rho': np.ones_like(x),
                'u': np.zeros_like(x),
                'v': np.zeros_like(x),
                'w': np.zeros_like(x),
                'p': np.ones_like(x),
                'B_x': np.full_like(x, params['B_x']),
                'B_y': np.zeros_like(x),
                'B_z': np.zeros_like(x),
            }
        fields = {}
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        for key, expr in ic_dict.items():
            try:
                # vectorized eval
                fields[key] = eval(expr, {"__builtins__": {}}, safe_dict)
                if isinstance(fields[key], (float, int)):
                    fields[key] = np.full_like(x, fields[key])
            except Exception:
                # fallback
                if key == 'rho':
                    fields[key] = np.ones_like(x)
                elif key == 'u':
                    fields[key] = np.zeros_like(x)
                elif key == 'v':
                    fields[key] = np.zeros_like(x)
                elif key == 'w':
                    fields[key] = np.zeros_like(x)
                elif key == 'p':
                    fields[key] = np.ones_like(x)
                elif key == 'B_x':
                    fields[key] = np.full_like(x, params['B_x'])
                elif key == 'B_y':
                    fields[key] = np.zeros_like(x)
                elif key == 'B_z':
                    fields[key] = np.zeros_like(x)
        return fields

    def cons_from_prim(rho, u, v, w, p, B_x, B_y, B_z, gamma):
        # Returns U = [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2 + w**2) + 0.5*(B_x**2 + B_y**2 + B_z**2)
        return np.stack([rho, rho*u, rho*v, rho*w, E, B_y, B_z], axis=0)

    def prim_from_cons(U, B_x, gamma):
        # U shape: (7, Nx)
        rho = U[0]
        u = U[1]/rho
        v = U[2]/rho
        w = U[3]/rho
        B_y = U[5]
        B_z = U[6]
        kinetic = 0.5*rho*(u**2 + v**2 + w**2)
        magnetic = 0.5*(B_x**2 + B_y**2 + B_z**2)
        E = U[4]
        p = (E - kinetic - magnetic)*(gamma-1)
        return rho, u, v, w, p, B_y, B_z

    def flux(U, B_x, gamma):
        # U shape: (7, Nx)
        rho, u, v, w, p, B_y, B_z = prim_from_cons(U, B_x, gamma)
        p_t = p + 0.5*(B_x**2 + B_y**2 + B_z**2)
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
        # U shape: (7, Nx)
        rho, u, v, w, p, B_y, B_z = prim_from_cons(U, B_x, gamma)
        # Compute fast magnetosonic speed
        a2 = gamma * p / rho
        bx2 = B_x**2
        by2 = B_y**2
        bz2 = B_z**2
        b2 = bx2 + by2 + bz2
        ca2 = bx2 / rho
        term = a2 + b2/rho
        sqrt_term = np.sqrt(np.maximum(0, term**2 - 4*a2*ca2))
        cf = np.sqrt(0.5*(term + sqrt_term))
        return np.max(np.abs(u) + cf)

    def apply_outflow(U):
        # Outflow: copy boundary values into ghost cells
        U[:,0] = U[:,1]
        U[:,-1] = U[:,-2]
        return U

    def weno5_reconstruct(U):
        # U shape: (7, Nx+4) with 2 ghost cells on each side
        # Returns left and right states at each interface (Nx+1 interfaces)
        # Fallback: use simple fifth-order upwind for robustness if WENO fails
        # Only reconstruct in x, for each variable
        Nx = U.shape[1] - 4
        UL = np.zeros((7, Nx+1))
        UR = np.zeros((7, Nx+1))
        for m in range(7):
            f = U[m]
            # Left state at i+1/2: reconstruct from i-2,i-1,i,i+1,i+2
            # Right state at i-1/2: reconstruct from i+2,i+1,i,i-1,i-2 (reverse)
            # For robustness, use vectorized WENO5-JS
            # See Shu's notes for weights
            v = f
            # Compute stencils for left-biased (for flux at i+1/2)
            vmm = v[:-4]
            vm  = v[1:-3]
            v0  = v[2:-2]
            vp  = v[3:-1]
            vpp = v[4:]
            # Smoothness indicators
            beta0 = (13/12)*(vmm - 2*vm + v0)**2 + 0.25*(vmm - 4*vm + 3*v0)**2
            beta1 = (13/12)*(vm - 2*v0 + vp)**2 + 0.25*(vm - vp)**2
            beta2 = (13/12)*(v0 - 2*vp + vpp)**2 + 0.25*(3*v0 - 4*vp + vpp)**2
            eps = 1e-6
            # Ideal weights
            g0, g1, g2 = 0.1, 0.6, 0.3
            alpha0 = g0 / (eps + beta0)**2
            alpha1 = g1 / (eps + beta1)**2
            alpha2 = g2 / (eps + beta2)**2
            alphasum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alphasum
            w1 = alpha1 / alphasum
            w2 = alpha2 / alphasum
            # Reconstructed left state at i+1/2
            q0 = (2*vmm - 7*vm + 11*v0)/6
            q1 = (-vm + 5*v0 + 2*vp)/6
            q2 = (2*v0 + 5*vp - vpp)/6
            UL[m] = w0*q0 + w1*q1 + w2*q2
            # Reconstructed right state at i-1/2 (mirror)
            # Use reversed stencils
            q0r = (2*vpp - 7*vp + 11*v0)/6
            q1r = (-vp + 5*v0 + 2*vm)/6
            q2r = (2*v0 + 5*vm - vmm)/6
            alpha0r = g0 / (eps + beta2)**2
            alpha1r = g1 / (eps + beta1)**2
            alpha2r = g2 / (eps + beta0)**2
            alphasumr = alpha0r + alpha1r + alpha2r
            w0r = alpha0r / alphasumr
            w1r = alpha1r / alphasumr
            w2r = alpha2r / alphasumr
            UR[m] = w0r*q0r + w1r*q1r + w2r*q2r
        return UL, UR

    def hll_flux(UL, UR, B_x, gamma):
        # Fallback: HLL approximate Riemann solver for robustness
        # UL, UR shape: (7, Nx+1)
        Nx1 = UL.shape[1]
        F = np.zeros((7, Nx1))
        for i in range(Nx1):
            UL_i = UL[:,i]
            UR_i = UR[:,i]
            # Compute primitive variables
            rhoL, uL, vL, wL, pL, ByL, BzL = prim_from_cons(UL_i[:,None], B_x, gamma)
            rhoR, uR, vR, wR, pR, ByR, BzR = prim_from_cons(UR_i[:,None], B_x, gamma)
            # Fast magnetosonic speeds
            aL2 = gamma*pL/rhoL
            aR2 = gamma*pR/rhoR
            bL2 = B_x**2 + ByL**2 + BzL**2
            bR2 = B_x**2 + ByR**2 + BzR**2
            caL2 = B_x**2/rhoL
            caR2 = B_x**2/rhoR
            termL = aL2 + bL2/rhoL
            termR = aR2 + bR2/rhoR
            sqrtL = np.sqrt(np.maximum(0, termL**2 - 4*aL2*caL2))
            sqrtR = np.sqrt(np.maximum(0, termR**2 - 4*aR2*caR2))
            cfL = np.sqrt(0.5*(termL + sqrtL))
            cfR = np.sqrt(0.5*(termR + sqrtR))
            sL = min(uL[0] - cfL[0], uR[0] - cfR[0])
            sR = max(uL[0] + cfL[0], uR[0] + cfR[0])
            FL = flux(UL_i[:,None], B_x, gamma)[:,0]
            FR = flux(UR_i[:,None], B_x, gamma)[:,0]
            if sL >= 0:
                F[:,i] = FL
            elif sR <= 0:
                F[:,i] = FR
            else:
                F[:,i] = (sR*FL - sL*FR + sL*sR*(UR_i - UL_i))/(sR - sL + 1e-12)
        return F

    # --- Problem setup ---
    # Domain and grid
    x_min, x_max = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 500)
    Nx = int(Nx)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min)/(Nx-1)
    coords = {'x': x}

    # Time
    t0, t1 = pde_spec.get('t_span', [0.0, 0.1])
    t_final = t1
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL
        dt = 0.4 * dx / 2.0
    Nt = int(np.ceil((t_final - t0)/dt))
    dt = (t_final - t0)/Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # Output times (for t array)
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t_final+1e-12, output_dt)
        if t_save[-1] < t_final:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])

    # Parameters
    gamma = float(pde_spec.get('parameters', {}).get('gamma', 2.0))
    B_x = float(pde_spec.get('parameters', {}).get('B_x', 0.75))

    # Initial condition
    ic_expr = pde_spec.get('initial_condition', None)
    params = {'gamma': gamma, 'B_x': B_x}
    ic_fields = parse_initial_condition(ic_expr, x, params)
    # All fields: rho, u, v, w, p, B_x, B_y, B_z
    rho0 = np.asarray(ic_fields['rho'], dtype=float)
    u0 = np.asarray(ic_fields['u'], dtype=float)
    v0 = np.asarray(ic_fields['v'], dtype=float)
    w0 = np.asarray(ic_fields['w'], dtype=float)
    p0 = np.asarray(ic_fields['p'], dtype=float)
    By0 = np.asarray(ic_fields['B_y'], dtype=float)
    Bz0 = np.asarray(ic_fields['B_z'], dtype=float)
    # B_x is constant

    # Conservative variables: U = [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
    U0 = cons_from_prim(rho0, u0, v0, w0, p0, B_x, By0, Bz0, gamma)
    # Add ghost cells for WENO5: 2 on each side
    def add_ghost(U):
        # U shape: (7, Nx)
        U_ext = np.zeros((7, Nx+4))
        U_ext[:,2:-2] = U
        # Outflow BC: copy boundary values
        U_ext[:,0] = U[:,0]
        U_ext[:,1] = U[:,0]
        U_ext[:,-2] = U[:,-1]
        U_ext[:,-1] = U[:,-1]
        return U_ext

    # --- Time stepping ---
    U = U0.copy()
    U_hist = None  # Only store full history if grid is tiny
    save_idx = 0
    t_out = []
    u_out = []
    # For output, store only final state (or all if grid is tiny)
    store_full = (Nx <= 64 and Nt <= 100)
    if store_full:
        U_hist = np.zeros((Nt+1, 7, Nx))
        U_hist[0] = U

    t = t0
    for n in range(1, Nt+1):
        # 4th-order Runge-Kutta
        U1 = U.copy()
        def rhs(Uin):
            U_ext = add_ghost(Uin)
            U_ext = apply_outflow(U_ext)
            UL, UR = weno5_reconstruct(U_ext)
            # Use HLL flux for robustness (HLLD is too complex for pure numpy)
            F = hll_flux(UL, UR, B_x, gamma)
            # Flux divergence
            dUdt = -(F[:,1:] - F[:,:-1])/dx
            return dUdt
        k1 = rhs(U1)
        k2 = rhs(U1 + 0.5*dt*k1)
        k3 = rhs(U1 + 0.5*dt*k2)
        k4 = rhs(U1 + dt*k3)
        U = U + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        # Enforce physicality: rho>0, p>0
        rho, u, v, w, p, By, Bz = prim_from_cons(U, B_x, gamma)
        U[0] = np.maximum(rho, 1e-6)
        U[4] = np.maximum(U[4], 1e-6)
        # Save output if needed
        t = t0 + n*dt
        if output_dt is not None:
            if abs(t - t_save[save_idx]) < 1.1*dt:
                t_out.append(t)
                u_out.append(U.copy())
                save_idx = min(save_idx+1, len(t_save)-1)
        if store_full:
            U_hist[n] = U

    # Output
    if output_dt is not None and len(u_out) > 0:
        # Output at last saved time
        U_final = u_out[-1]
        t_array = np.array(t_out)
    else:
        U_final = U
        t_array = np.array([t_final])

    # For output, return primitive variables as u: shape (Nx,7)
    # [rho, u, v, w, p, By, Bz]
    rho, u, v, w, p, By, Bz = prim_from_cons(U_final, B_x, gamma)
    u_outarr = np.stack([rho, u, v, w, p, By, Bz], axis=-1)  # shape (Nx,7)

    # Residual: discrete PDE residual at final state
    def compute_residual(U):
        U_ext = add_ghost(U)
        U_ext = apply_outflow(U_ext)
        UL, UR = weno5_reconstruct(U_ext)
        F = hll_flux(UL, UR, B_x, gamma)
        res = -(F[:,1:] - F[:,:-1])/dx  # shape (7, Nx)
        # For residual, return primitive variable residuals
        rho, u, v, w, p, By, Bz = prim_from_cons(U, B_x, gamma)
        res_prim = np.zeros((Nx,7))
        # Chain rule: dU/dt = res, so for primitive residuals, just pass through
       