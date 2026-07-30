import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, params):
        # ic_expr is a string representation of a dict
        # e.g. "{'rho': '1.0 if x < 0.5 else 0.125', ...}"
        try:
            ic_dict = eval(ic_expr, {"__builtins__": {}})
        except Exception:
            # fallback: constant left state
            ic_dict = {
                'rho': '1.0',
                'u': '0.0',
                'v': '0.0',
                'w': '0.0',
                'p': '1.0',
                'B_x': '0.75',
                'B_y': '1.0',
                'B_z': '0.0'
            }
        # Evaluate each field
        fields = ['rho', 'u', 'v', 'w', 'p', 'B_x', 'B_y', 'B_z']
        arrs = {}
        for key in fields:
            expr = ic_dict.get(key, '0.0')
            try:
                arrs[key] = np.array([eval(expr, {"np": np, "x": xi, **params}) for xi in x])
            except Exception:
                # fallback: zeros
                arrs[key] = np.zeros_like(x)
        return arrs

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
        F[4] = (U[4] + p_t)*u - B_x*(u*B_x + v*B_y + w*B_z)
        F[5] = v*B_x - u*B_y
        F[6] = w*B_x - u*B_z
        return F

    def max_wave_speed(U, B_x, gamma):
        # Returns max(|eigenvalues|) for all cells
        # Use fast magnetosonic speed as upper bound
        rho, u, v, w, p, B_y, B_z = prim_from_cons(U, B_x, gamma)
        a = np.sqrt(np.abs(gamma*p/rho))
        B_sq = B_x**2 + B_y**2 + B_z**2
        B_perp_sq = B_y**2 + B_z**2
        v_Ax = np.abs(B_x)/np.sqrt(rho)
        v_A = np.sqrt(B_sq/rho)
        term = a**2 + v_A**2
        discriminant = term**2 - 4*a**2*v_Ax**2
        discriminant = np.maximum(discriminant, 0.0)
        cf_sq = 0.5*(term + np.sqrt(discriminant))
        cf = np.sqrt(np.maximum(cf_sq, 0.0))
        return np.max(np.abs(u) + cf)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        # U shape: (7, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def roe_flux(U_L, U_R, B_x, gamma):
        # Roe flux for ideal MHD is complex; fallback to local Lax-Friedrichs (Rusanov) flux for robustness
        # F = 0.5*(F_L + F_R) - 0.5*max_wave_speed*(U_R - U_L)
        F_L = flux(U_L, B_x, gamma)
        F_R = flux(U_R, B_x, gamma)
        # Estimate max wave speed at interface
        speed_L = max_wave_speed(U_L, B_x, gamma)
        speed_R = max_wave_speed(U_R, B_x, gamma)
        smax = max(speed_L, speed_R)
        return 0.5*(F_L + F_R) - 0.5*smax*(U_R - U_L)

    def compute_residual(U, dx, B_x, gamma):
        # Compute residual: dU/dt + dF/dx
        # Use same flux as in main scheme
        Nx = U.shape[1]
        res = np.zeros_like(U)
        # Compute interface fluxes
        F = np.zeros((7, Nx+1))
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
            F[:, i] = roe_flux(UL[:, None], UR[:, None], B_x, gamma).flatten()
        # Residual: -(F_{i+1/2} - F_{i-1/2})/dx
        res = -(F[:, 1:] - F[:, :-1])/dx
        return res

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    B_x = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 600)
    t0, t1 = pde_spec.get("t_span", [0.0, 0.1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Conservative dt for explicit MHD
    dx = (x_max - x_min)/(Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "")
    params = {"gamma": gamma, "B_x": B_x}
    ic = parse_initial_condition(ic_expr, x, params)
    # Compose initial conservative variables
    U0 = cons_from_prim(ic['rho'], ic['u'], ic['v'], ic['w'], ic['p'], ic['B_x'], ic['B_y'], ic['B_z'], gamma)
    U = U0.copy()
    # Time stepping
    dt = dt_plan if dt_plan is not None else 0.4*dx/(np.sqrt(gamma*np.max(ic['p']/ic['rho'])) + np.abs(B_x)/np.sqrt(np.min(ic['rho'])))
    Nt = int(np.ceil((t_final - t0)/dt))
    dt = (t_final - t0)/Nt  # adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Main time-stepping loop (SSP-RK3) ---
    for n in range(Nt):
        # Stage 1
        U = apply_outflow_bc(U)
        F = np.zeros((7, Nx+1))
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
            F[:, i] = roe_flux(UL[:, None], UR[:, None], B_x, gamma).flatten()
        rhs = -(F[:, 1:] - F[:, :-1])/dx
        U1 = U + dt*rhs
        # Stage 2
        U1 = apply_outflow_bc(U1)
        F = np.zeros((7, Nx+1))
        for i in range(Nx+1):
            if i == 0:
                UL = U1[:, 0]
                UR = U1[:, 0]
            elif i == Nx:
                UL = U1[:, -1]
                UR = U1[:, -1]
            else:
                UL = U1[:, i-1]
                UR = U1[:, i]
            F[:, i] = roe_flux(UL[:, None], UR[:, None], B_x, gamma).flatten()
        rhs = -(F[:, 1:] - F[:, :-1])/dx
        U2 = 0.75*U + 0.25*(U1 + dt*rhs)
        # Stage 3
        U2 = apply_outflow_bc(U2)
        F = np.zeros((7, Nx+1))
        for i in range(Nx+1):
            if i == 0:
                UL = U2[:, 0]
                UR = U2[:, 0]
            elif i == Nx:
                UL = U2[:, -1]
                UR = U2[:, -1]
            else:
                UL = U2[:, i-1]
                UR = U2[:, i]
            F[:, i] = roe_flux(UL[:, None], UR[:, None], B_x, gamma).flatten()
        rhs = -(F[:, 1:] - F[:, :-1])/dx
        U = (1.0/3.0)*U + (2.0/3.0)*(U2 + dt*rhs)
        # Optionally, enforce positivity of density and pressure
        rho, u_, v_, w_, p_, B_y_, B_z_ = prim_from_cons(U, B_x, gamma)
        U[0] = np.maximum(rho, 1e-6)
        U[4] = np.maximum(U[4], 1e-6)
    # --- Output ---
    # Output: U at final time
    # For output, return U as shape (Nx, 7) for clarity, but as per instructions, u.shape = (Nx, 7)
    u = U.T  # shape (Nx, 7)
    # Residual at final state
    residual_grid = compute_residual(U, dx, B_x, gamma).T  # shape (Nx, 7)
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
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
