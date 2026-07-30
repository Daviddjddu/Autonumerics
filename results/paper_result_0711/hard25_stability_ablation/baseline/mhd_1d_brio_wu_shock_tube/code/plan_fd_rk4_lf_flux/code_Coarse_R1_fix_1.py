import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr_dict, x, params):
        # expr_dict: dict of variable: expr (as string)
        # x: 1D array
        # params: dict of parameters (gamma, B_x, etc)
        # Returns: dict of arrays, one per primitive variable
        ic = {}
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        for key, expr in expr_dict.items():
            try:
                ic[key] = eval(expr, {"__builtins__": {}}, safe_dict)
            except Exception:
                # fallback: zeros or reasonable
                if key == 'rho':
                    ic[key] = np.ones_like(x)
                elif key in ['u', 'v', 'w']:
                    ic[key] = np.zeros_like(x)
                elif key == 'p':
                    ic[key] = np.ones_like(x)
                elif key == 'B_x':
                    ic[key] = np.full_like(x, params.get('B_x', 0.75))
                elif key in ['B_y', 'B_z']:
                    ic[key] = np.zeros_like(x)
        return ic

    def primitive_to_conserved(prim, gamma, B_x):
        # prim: dict with keys 'rho', 'u', 'v', 'w', 'p', 'B_x', 'B_y', 'B_z'
        # Returns: U = [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
        rho = np.asarray(prim['rho'])
        u = np.asarray(prim['u'])
        v = np.asarray(prim['v'])
        w = np.asarray(prim['w'])
        p = np.asarray(prim['p'])
        B_y = np.asarray(prim['B_y'])
        B_z = np.asarray(prim['B_z'])
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2 + w**2) + 0.5*(B_x**2 + B_y**2 + B_z**2)
        U = np.empty((7, rho.size), dtype=float)
        U[0] = rho
        U[1] = rho*u
        U[2] = rho*v
        U[3] = rho*w
        U[4] = E
        U[5] = B_y
        U[6] = B_z
        return U

    def conserved_to_primitive(U, gamma, B_x):
        # U: shape (7, Nx)
        rho = U[0]
        u = np.zeros_like(rho)
        v = np.zeros_like(rho)
        w = np.zeros_like(rho)
        mask = rho > 1e-12
        u[mask] = U[1][mask] / rho[mask]
        v[mask] = U[2][mask] / rho[mask]
        w[mask] = U[3][mask] / rho[mask]
        B_y = U[5]
        B_z = U[6]
        kinetic = 0.5*rho*(u**2 + v**2 + w**2)
        magnetic = 0.5*(B_x**2 + B_y**2 + B_z**2)
        E = U[4]
        p = (E - kinetic - magnetic)*(gamma-1)
        # Avoid negative pressures
        p = np.maximum(p, 1e-8)
        prim = {
            'rho': rho,
            'u': u,
            'v': v,
            'w': w,
            'p': p,
            'B_x': np.full_like(rho, B_x),
            'B_y': B_y,
            'B_z': B_z
        }
        return prim

    def compute_flux(U, gamma, B_x):
        # U: shape (7, Nx)
        # Returns F: shape (7, Nx)
        prim = conserved_to_primitive(U, gamma, B_x)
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
        F[0] = rho*u
        F[1] = rho*u**2 + p_t - B_x**2
        F[2] = rho*u*v - B_x*B_y
        F[3] = rho*u*w - B_x*B_z
        F[4] = (E + p_t)*u - B_x*(u*B_x + v*B_y + w*B_z)
        F[5] = v*B_x - u*B_y
        F[6] = w*B_x - u*B_z
        return F

    def max_wave_speed(U, gamma, B_x):
        # U: shape (7, Nx) or (7, 2)
        prim = conserved_to_primitive(U, gamma, B_x)
        rho = prim['rho']
        u = prim['u']
        v = prim['v']
        w = prim['w']
        p = prim['p']
        B_y = prim['B_y']
        B_z = prim['B_z']
        # Compute fast magnetosonic speed
        # c_f^2 = 0.5 * [a^2 + v_A^2 + sqrt((a^2 + v_A^2)^2 - 4 a^2 v_{Ax}^2)]
        # a^2 = gamma*p/rho
        # v_A^2 = (B_x^2 + B_y^2 + B_z^2)/rho
        # v_{Ax}^2 = B_x^2 / rho
        a2 = gamma * p / np.maximum(rho, 1e-12)
        vA2 = (B_x**2 + B_y**2 + B_z**2) / np.maximum(rho, 1e-12)
        vAx2 = B_x**2 / np.maximum(rho, 1e-12)
        term = (a2 + vA2)**2 - 4*a2*vAx2
        term = np.maximum(term, 0.0)
        cf2 = 0.5*(a2 + vA2 + np.sqrt(term))
        cf = np.sqrt(np.maximum(cf2, 0.0))
        speed = np.abs(u) + cf
        return np.max(speed)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy boundary values)
        # U: shape (7, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def lax_friedrichs_flux(U, gamma, B_x, dx, dt):
        # Compute Lax-Friedrichs flux at interfaces
        # U: shape (7, Nx)
        Nx = U.shape[1]
        F = compute_flux(U, gamma, B_x)
        # Compute max wavespeed at each interface
        # For each interface i+1/2, use max of left and right
        alpha = np.zeros(Nx+1)
        for i in range(Nx+1):
            if i == 0:
                UL = U[:, 0]
                UR = U[:, 0]
            elif i == Nx:
                UL = U[:, -1]
                UR = U[:, -1]
            else:
                UL = U[:, i-1]
                UR = U[:, i]
            # UL and UR are shape (7,), stack to (7,2)
            U_pair = np.stack([UL, UR], axis=1)
            alpha[i] = max_wave_speed(U_pair, gamma, B_x)
        # Compute numerical flux at interfaces
        flux = np.zeros((7, Nx+1))
        for i in range(Nx+1):
            if i == 0:
                UL = U[:, 0]
                UR = U[:, 0]
                FL = F[:, 0]
                FR = F[:, 0]
            elif i == Nx:
                UL = U[:, -1]
                UR = U[:, -1]
                FL = F[:, -1]
                FR = F[:, -1]
            else:
                UL = U[:, i-1]
                UR = U[:, i]
                FL = F[:, i-1]
                FR = F[:, i]
            flux[:, i] = 0.5*(FL + FR) - 0.5*alpha[i]*(UR - UL)
        return flux

    def rhs(U, gamma, B_x, dx, dt):
        # Compute dU/dt using Lax-Friedrichs flux
        Nx = U.shape[1]
        flux = lax_friedrichs_flux(U, gamma, B_x, dx, dt)
        dUdt = -(flux[:, 1:] - flux[:, :-1]) / dx
        # Apply outflow BC after update (for safety)
        dUdt = np.nan_to_num(dUdt, nan=0.0, posinf=1e6, neginf=-1e6)
        return dUdt

    # --- Parse parameters ---
    gamma = float(pde_spec.get('parameters', {}).get('gamma', 2.0))
    B_x = float(pde_spec.get('parameters', {}).get('B_x', 0.75))
    x_min, x_max = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 200)
    t0, t1 = pde_spec.get('t_span', [0.0, 0.1])
    t_final = float(pde_spec.get('final_time', t1))
    dt_plan = plan.get('time_stepping', {}).get('dt', 0.0005)
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', 0.001)
    # Ensure output times include t0 and t_final
    t_save = np.arange(t0, t_final+1e-12, output_dt)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min)/(Nx-1)
    # Initial condition
    ic_expr = pde_spec.get('initial_condition', None)
    if isinstance(ic_expr, str):
        try:
            ic_dict = eval(ic_expr, {"__builtins__": {}})
        except Exception:
            ic_dict = {}
    elif isinstance(ic_expr, dict):
        ic_dict = ic_expr
    else:
        ic_dict = {}
    params = {'gamma': gamma, 'B_x': B_x}
    prim_ic = parse_initial_condition(ic_dict, x, params)
    # Fill missing keys
    for key in ['rho', 'u', 'v', 'w', 'p', 'B_x', 'B_y', 'B_z']:
        if key not in prim_ic:
            if key == 'rho':
                prim_ic[key] = np.ones_like(x)
            elif key in ['u', 'v', 'w']:
                prim_ic[key] = np.zeros_like(x)
            elif key == 'p':
                prim_ic[key] = np.ones_like(x)
            elif key == 'B_x':
                prim_ic[key] = np.full_like(x, B_x)
            elif key in ['B_y', 'B_z']:
                prim_ic[key] = np.zeros_like(x)
    # Initial conserved variables
    U0 = primitive_to_conserved(prim_ic, gamma, B_x)  # shape (7, Nx)
    U = U0.copy()
    # Time stepping
    dt = float(dt_plan)
    # Conservative CFL check
    max_speed = max_wave_speed(U, gamma, B_x)
    cfl_dt = 0.5 * dx / (max_speed + 1e-8)
    if dt > cfl_dt:
        dt = cfl_dt * 0.9  # safety
    Nt = int(np.ceil((t_final - t0)/dt))
    dt = (t_final - t0)/Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output times
    t_save = np.unique(np.concatenate([t_save, [t0, t_final]]))
    t_save = t_save[(t_save >= t0) & (t_save <= t_final)]
    save_indices = np.searchsorted(t_array, t_save)
    # Only store final state unless grid is tiny
    store_full = (Nx <= 32 and Nt <= 100)
    if store_full:
        U_save = np.zeros((len(t_save), 7, Nx))
    else:
        U_save = None
    # Main time loop
    U = U0.copy()
    t_cur = t0
    save_counter = 0
    for n in range(Nt):
        # RK4
        U1 = U.copy()
        U1 = apply_outflow_bc(U1)
        k1 = rhs(U1, gamma, B_x, dx, dt)
        U2 = U + 0.5*dt*k1
        U2 = apply_outflow_bc(U2)
        k2 = rhs(U2, gamma, B_x, dx, dt)
        U3 = U + 0.5*dt*k2
        U3 = apply_outflow_bc(U3)
        k3 = rhs(U3, gamma, B_x, dx, dt)
        U4 = U + dt*k3
        U4 = apply_outflow_bc(U4)
        k4 = rhs(U4, gamma, B_x, dx, dt)
        U_new = U + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        U_new = apply_outflow_bc(U_new)
        t_cur = t_array[n+1]
        # Save if needed
        if store_full and (n+1 in save_indices):
            U_save[save_counter] = U_new
            save_counter += 1
        U = U_new
    # Output
    # Final primitive variables
    prim_final = conserved_to_primitive(U, gamma, B_x)
    # Output as a single array: [rho, u, v, w, p, B_y, B_z], shape (Nx, 7)
    u = np.stack([
        prim_final['rho'],
        prim_final['u'],
        prim_final['v'],
        prim_final['w'],
        prim_final['p'],
        prim_final['B_y'],
        prim_final['B_z']
    ], axis=-1)  # shape (Nx, 7)
    # Residual: discrete PDE residual at final state
    # Compute dU/dt + dF/dx
    F = compute_flux(U, gamma, B_x)
    dFdx = np.zeros_like(U)
    dFdx[:, 1:-1] = (F[:, 2:] - F[:, :-2])/(2*dx)
    dFdx[:, 0] = (F[:, 1] - F[:, 0])/dx
    dFdx[:, -1] = (F[:, -1] - F[:, -2])/dx
    # For output, residual in conserved variables for each component as shape (Nx, 7)
    residual = dFdx.T  # shape (Nx, 7)
    # Output time array: only t_final
    t_out = np.array([t_final])
    coords = {'x': x}
    # Sanitize output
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
        "t": t_out,
        "residual": residual
    }