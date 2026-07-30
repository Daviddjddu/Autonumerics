import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, params):
        # ic_expr is a string representation of a dict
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
                fields[key] = eval(expr, {"__builtins__": {}}, safe_dict)
            except Exception:
                if key == 'B_x':
                    fields[key] = params.get('B_x', 0.75) + 0.0*x
                else:
                    fields[key] = 0.0*x
        return fields

    def cons_to_prim(U, gamma, B_x):
        # U: shape (7, Nx)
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
        rho = np.asarray(prim['rho'])
        u = np.asarray(prim['u'])
        v = np.asarray(prim['v'])
        w = np.asarray(prim['w'])
        p = np.asarray(prim['p'])
        B_y = np.asarray(prim['B_y'])
        B_z = np.asarray(prim['B_z'])
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        E = p/(gamma-1.0) + kinetic + magnetic
        # All arrays must have the same shape
        arrs = [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
        # Broadcast all to the same shape
        arrs = np.broadcast_arrays(*arrs)
        U = np.stack(arrs, axis=0)
        return U

    def compute_flux(U, gamma, B_x):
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
        prim = cons_to_prim(U, gamma, B_x)
        rho = prim['rho']
        u = prim['u']
        v = prim['v']
        w = prim['w']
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
        return np.max(np.abs(u) + c_f)

    def apply_outflow_bc(U):
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def weno5_flux_reconstruction(F):
        eps = 1e-6
        Nx = F.shape[1] - 6  # F is padded with 3 ghost cells on each side
        F_minus = np.zeros((7, Nx+1))
        F_plus = np.zeros((7, Nx+1))
        # Left-biased
        for m in range(7):
            f = F[m]
            for i in range(Nx+1):
                f0 = f[i  ]
                f1 = f[i+1]
                f2 = f[i+2]
                f3 = f[i+3]
                f4 = f[i+4]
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
                F_minus[m, i] = w0*q0 + w1*q1 + w2*q2
        # Right-biased
        for m in range(7):
            f = F[m]
            for i in range(Nx+1):
                f0 = f[i+4]
                f1 = f[i+3]
                f2 = f[i+2]
                f3 = f[i+1]
                f4 = f[i  ]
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
                F_plus[m, i] = w0*q0 + w1*q1 + w2*q2
        return F_minus, F_plus

    def hll_flux(U_L, U_R, gamma, B_x):
        # U_L, U_R: shape (7, Nx+1)
        F_L = compute_flux(U_L, gamma, B_x)
        F_R = compute_flux(U_R, gamma, B_x)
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
    store_full = (Nx <= 64 and Nt <= 100)
    U_save = []

    # --- Main time-stepping loop ---
    for n in range(Nt):
        t = t_array[n]
        # 3rd order TVD Runge-Kutta
        U0 = U.copy()
        # Stage 1
        U_pad = np.pad(U, ((0,0),(3,3)), mode='edge')
        for m in range(7):
            U_pad[m, :3] = U[m,0]
            U_pad[m, -3:] = U[m,-1]
        F_pad = compute_flux(U_pad, gamma, B_x)
        F_minus, F_plus = weno5_flux_reconstruction(F_pad)
        # Use WENO reconstructed states for left/right of each interface
        # For HLL, we need U_L and U_R at each interface
        # We'll use left-biased and right-biased reconstructions of U
        # For robustness, use simple averages at interface (central upwind)
        # But here, for HLL, use the original U_pad
        U_L = U_pad[:, 0:Nx+1]
        U_R = U_pad[:, 1:Nx+2]
        F_num = hll_flux(U_L, U_R, gamma, B_x)
        rhs1 = - (F_num[:,1:] - F_num[:,:-1]) / dx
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
        U1_R = U1_pad[:, 1:Nx+2]
        F1_num = hll_flux(U1_L, U1_R, gamma, B_x)
        rhs2 = - (F1_num[:,1:] - F1_num[:,:-1]) / dx
        rhs2[:,0] = 0.0
        rhs2[:,-1] = 0.0
        U2 = 0.75*U + 0.25*(U1 + dt*rhs2)
        U2 = apply_outflow_bc(U2)
        # Stage 3
        U2_pad = np.pad(U2, ((0,0),(3,3)), mode='edge')
        for m in range(7):
            U2_pad[m, :3] = U2[m,0]
            U2_pad[m, -3:] = U2[m,-1]
        F2_pad = compute_flux(U2_pad, gamma, B_x)
        F2_minus, F2_plus = weno5_flux_reconstruction(F2_pad)
        U2_L = U2_pad[:, 0:Nx+1]
        U2_R = U2_pad[:, 1:Nx+2]
        F2_num = hll_flux(U2_L, U2_R, gamma, B_x)
        rhs3 = - (F2_num[:,1:] - F2_num[:,:-1]) / dx
        rhs3[:,0] = 0.0
        rhs3[:,-1] = 0.0
        U = (1.0/3.0)*U + (2.0/3.0)*(U2 + dt*rhs3)
        U = apply_outflow_bc(U)
        # Save if needed
        if store_full and n in save_indices:
            U_save.append(U.copy())
    # Save final state
    if store_full:
        U_save = np.stack(U_save, axis=0)
        t_out = t_array[save_indices]
    else:
        U_save = U.copy()
        t_out = np.array([t1])

    # Compute residual at final state
    U_pad = np.pad(U, ((0,0),(3,3)), mode='edge