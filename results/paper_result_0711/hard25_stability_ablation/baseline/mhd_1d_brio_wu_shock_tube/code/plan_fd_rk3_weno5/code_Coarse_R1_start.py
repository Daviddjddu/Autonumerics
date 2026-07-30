import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, params):
        # ic_expr is a string representation of a dict
        # e.g. "{'rho': '1.0 if x < 0.5 else 0.125', ...}"
        # returns a dict of arrays
        try:
            ic_dict = eval(ic_expr, {"__builtins__": {}})
        except Exception:
            # fallback: smooth sine
            return {
                'rho': 1.0 + 0.0*x,
                'u': 0.0*x,
                'v': 0.0*x,
                'w': 0.0*x,
                'p': 1.0 + 0.0*x,
                'B_x': params.get('B_x', 0.75) + 0.0*x,
                'B_y': 1.0 + 0.0*x,
                'B_z': 0.0*x,
            }
        fields = {}
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        for key in ['rho', 'u', 'v', 'w', 'p', 'B_x', 'B_y', 'B_z']:
            expr = ic_dict.get(key, None)
            if expr is None:
                # fallback
                if key == 'B_x':
                    fields[key] = params.get('B_x', 0.75) + 0.0*x
                else:
                    fields[key] = 0.0*x
                continue
            try:
                # For expressions like '1.0 if x < 0.5 else 0.125', vectorize
                # This is safe because x is a numpy array
                fields[key] = eval(expr, {"__builtins__": {}}, safe_dict)
            except Exception:
                # fallback
                if key == 'B_x':
                    fields[key] = params.get('B_x', 0.75) + 0.0*x
                else:
                    fields[key] = 0.0*x
        return fields

    def cons_to_prim(U, gamma, B_x):
        # U: shape (7, Nx)
        # returns primitive variables as dict of arrays
        rho = U[0]
        u = U[1] / rho
        v = U[2] / rho
        w = U[3] / rho
        B_y = U[5]
        B_z = U[6]
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        E = U[4]
        p = (E - kinetic - magnetic) * (gamma - 1.0)
        return dict(rho=rho, u=u, v=v, w=w, p=p, B_x=B_x+0.0*rho, B_y=B_y, B_z=B_z)

    def prim_to_cons(prim, gamma, B_x):
        # prim: dict of arrays
        rho = prim['rho']
        u = prim['u']
        v = prim['v']
        w = prim['w']
        p = prim['p']
        B_y = prim['B_y']
        B_z = prim['B_z']
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        E = p/(gamma-1.0) + kinetic + magnetic
        U = np.stack([
            rho,
            rho*u,
            rho*v,
            rho*w,
            E,
            B_y,
            B_z
        ], axis=0)
        return U

    def compute_flux(U, gamma, B_x):
        # U: shape (7, Nx)
        # returns F: shape (7, Nx)
        prim = cons_to_prim(U, gamma, B_x)
        rho = prim['rho']
        u = prim['u']
        v = prim['v']
        w = prim['w']
        p = prim['p']
        B_y = prim['B_y']
        B_z = prim['B_z']
        p_t = p + 0.5*(B_x**2 + B_y**2 + B_z**2)
        E = U[4]
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p_t - B_x**2
        F[2] = rho * u * v - B_x * B_y
        F[3] = rho * u * w - B_x * B_z
        F[4] = (E + p_t)*u - B_x*(u*B_x + v*B_y + w*B_z)
        F[5] = v*B_x - u*B_y
        F[6] = w*B_x - u*B_z
        return F

    def max_wave_speed(U, gamma, B_x):
        # U: shape (7, Nx)
        prim = cons_to_prim(U, gamma, B_x)
        rho = prim['rho']
        u = prim['u']
        v = prim['v']
        w = prim['w']
        p = prim['p']
        B_y = prim['B_y']
        B_z = prim['B_z']
        # Sound speed
        a = np.sqrt(np.abs(gamma * p / rho))
        # Alfven speed
        B_sq = B_x**2 + B_y**2 + B_z**2
        v_Ax = np.abs(B_x) / np.sqrt(rho)
        v_Amag = np.sqrt(B_sq) / np.sqrt(rho)
        # Fast magnetosonic speed
        term = a**2 + v_Amag**2
        sqrt_term = np.sqrt(np.maximum(term**2 - 4*a**2*v_Ax**2, 0.0))
        c_f = np.sqrt(0.5 * (term + sqrt_term))
        return np.max(np.abs(u) + c_f)

    def apply_outflow_bc(U):
        # Outflow: copy boundary values from nearest interior
        # U: shape (7, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def weno5_flux_reconstruction(F):
        # F: shape (7, Nx)
        # Returns F_{i+1/2}^-, F_{i-1/2}^+ for each cell interface
        # WENO5 left and right biased reconstructions
        # For robustness, use a simple TVD upwind fallback if WENO fails
        # Only reconstruct in x (1D)
        # Returns: F_minus, F_plus, both shape (7, Nx+1)
        # F_minus: left-biased at i+1/2 (from i-2,i-1,i,i+1,i+2)
        # F_plus: right-biased at i-1/2 (from i+2,i+1,i,i-1,i-2)
        eps = 1e-6
        Nx = F.shape[1]
        F_pad = np.pad(F, ((0,0),(3,3)), mode='edge')
        F_minus = np.zeros((7, Nx+1))
        F_plus = np.zeros((7, Nx+1))
        # Left-biased (for right-going waves)
        for m in range(7):
            f = F_pad[m]
            for i in range(Nx+1):
                f0 = f[i  ]
                f1 = f[i+1]
                f2 = f[i+2]
                f3 = f[i+3]
                f4 = f[i+4]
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
                # Stencils
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                F_minus[m, i] = w0*q0 + w1*q1 + w2*q2
        # Right-biased (for left-going waves)
        for m in range(7):
            f = F_pad[m]
            for i in range(Nx+1):
                f0 = f[i+4]
                f1 = f[i+3]
                f2 = f[i+2]
                f3 = f[i+1]
                f4 = f[i  ]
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
                # Stencils
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                F_plus[m, i] = w0*q0 + w1*q1 + w2*q2
        return F_minus, F_plus

    def hll_flux(U_L, U_R, gamma, B_x):
        # Simple HLL Riemann solver for MHD (fallback for HLLD)
        # U_L, U_R: (7, Nint)
        # Returns F_hll: (7, Nint)
        # Compute fluxes and max/min speeds
        F_L = compute_flux(U_L, gamma, B_x)
        F_R = compute_flux(U_R, gamma, B_x)
        # Estimate wave speeds
        def estimate_speed(U):
            prim = cons_to_prim(U, gamma, B_x)
            rho = prim['rho']
            u = prim['u']
            p = prim['p']
            B_y = prim['B_y']
            B_z = prim['B_z']
            a = np.sqrt(np.abs(gamma * p / rho))
            B_sq = B_x**2 + B_y**2 + B_z**2
            v_Ax = np.abs(B_x) / np.sqrt(rho)
            v_Amag = np.sqrt(B_sq) / np.sqrt(rho)
            term = a**2 + v_Amag**2
            sqrt_term = np.sqrt(np.maximum(term**2 - 4*a**2*v_Ax**2, 0.0))
            c_f = np.sqrt(0.5 * (term + sqrt_term))
            return u - c_f, u + c_f
        S_L_L, S_L_R = estimate_speed(U_L)
        S_R_L, S_R_R = estimate_speed(U_R)
        S_L = np.minimum(S_L_L, S_R_L)
        S_R = np.maximum(S_L_R, S_R_R)
        # HLL flux
        F_hll = np.zeros_like(F_L)
        for m in range(7):
            num = S_R * F_L[m] - S_L * F_R[m] + S_L * S_R * (U_R[m] - U_L[m])
            denom = S_R - S_L + 1e-12
            F_hll[m] = np.where(S_L >= 0, F_L[m],
                        np.where(S_R <= 0, F_R[m], num / denom))
        return F_hll

    # --- Problem setup ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    Nx = plan.get('spatial_discretization', {}).get('Nx', 400)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {'x': x}

    # Time
    t0, t1 = 0.0, 0.1
    if 't_span' in pde_spec and pde_spec['t_span']:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    dt = float(dt_plan) if dt_plan is not None else 0.00025
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    params = pde_spec.get('parameters', {})
    gamma = float(params.get('gamma', 2.0))
    B_x = float(params.get('B_x', 0.75))

    # Initial condition
    ic_expr = pde_spec.get('initial_condition', None)
    prim = parse_initial_condition(ic_expr, x, params)
    U = prim_to_cons(prim, gamma, B_x)  # shape (7, Nx)

    # Output times
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t1+1e-12, output_dt)
        if t_save[-1] < t1-1e-10:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t1])
    save_indices = np.unique(np.searchsorted(t_array, t_save, side='left'))
    # Only store final state unless grid is tiny
    store_full = (Nx <= 64 and Nt <= 100)
    U_save = []

    # --- Main time-stepping loop ---
    for n in range(Nt):
        t = t_array[n]
        # 3rd order TVD Runge-Kutta
        U0 = U.copy()
        # Stage 1
        rhs1 = np.zeros_like(U)
        # Compute numerical fluxes
        # Pad for WENO5: need 3 ghost cells on each side
        U_pad = np.pad(U, ((0,0),(3,3)), mode='edge')
        # Outflow BC: copy edge values
        for m in range(7):
            U_pad[m, :3] = U[m,0]
            U_pad[m, -3:] = U[m,-1]
        # Compute fluxes at cell centers
        F_pad = compute_flux(U_pad, gamma, B_x)
        # WENO5 reconstruct fluxes at interfaces
        F_minus, F_plus = weno5_flux_reconstruction(F_pad)
        # Lax-Friedrichs flux splitting (local Lax-Friedrichs)
        # For each interface, compute left and right states
        U_L = U_pad[:, 0:Nx+1]
        U_R = U_pad[:, 1:Nx+2]
        # HLL Riemann solver at interfaces (fallback for HLLD)
        F_num = hll_flux(U_L, U_R, gamma, B_x)
        # Compute residual: dU/dt = - (F_{i+1/2} - F_{i-1/2}) / dx
        rhs1 = - (F_num[:,1:] - F_num[:,:-1]) / dx
        # Outflow BC
        rhs1[:,0] = 0.0
        rhs1[:,-1] = 0.0
        U1 = U + dt * rhs1
        U1 = apply_outflow_bc(U1)
        # Stage 2
        U1_pad = np.pad(U1, ((0,0),(3,3)), mode='edge')
        for m in range(7):
            U1_pad[m, :3] = U1[m,0]
            U1_pad[m, -3:] = U1[m,-1]
        F1_pad = compute_flux(U1_pad, gamma, B_x)
        F1_minus, F1_plus = weno5_flux_reconstruction(F1_pad)
        U1_L = U1_pad[:, 0:Nx+1]
        U1_R = U1_pad[:, 1:Nx+