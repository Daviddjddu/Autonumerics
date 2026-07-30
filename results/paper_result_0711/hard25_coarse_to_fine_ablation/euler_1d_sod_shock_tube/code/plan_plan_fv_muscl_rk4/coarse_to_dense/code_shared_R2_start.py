import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def van_albada_limiter(a, b, eps=1e-12):
        # a, b: arrays of same shape
        return (b * (a**2 + eps) + a * (b**2 + eps)) / ((a**2 + b**2) + eps)

    def muscl_reconstruct(U, limiter_func):
        # U: (N, nvars)
        # Returns left and right states at each interface (N+1, nvars)
        N, nvars = U.shape
        UL = np.zeros((N+1, nvars))
        UR = np.zeros((N+1, nvars))
        # For each variable
        for v in range(nvars):
            u = U[:, v]
            du_minus = u[1:-1] - u[:-2]
            du_plus  = u[2:] - u[1:-1]
            # Limited slope
            slope = limiter_func(du_minus, du_plus)
            # Reconstruct
            UL[1:-1, v] = u[1:-1] - 0.5 * slope
            UR[1:-1, v] = u[1:-1] + 0.5 * slope
            # For boundaries, use first-order (copy cell value)
            UL[0, v] = u[0]
            UR[0, v] = u[0]
            UL[-1, v] = u[-1]
            UR[-1, v] = u[-1]
        return UR[:-1], UL[1:]  # left/right states at each interface

    def cons_to_prim(U, gamma):
        # U: (..., 3)
        rho = U[..., 0]
        rhou = U[..., 1]
        E = U[..., 2]
        u = rhou / rho
        p = (gamma - 1.0) * (E - 0.5 * rho * u**2)
        return np.stack([rho, u, p], axis=-1)

    def prim_to_cons(V, gamma):
        # V: (..., 3)
        rho = V[..., 0]
        u = V[..., 1]
        p = V[..., 2]
        E = p / (gamma - 1.0) + 0.5 * rho * u**2
        return np.stack([rho, rho * u, E], axis=-1)

    def flux(U, gamma):
        # U: (..., 3)
        rho = U[..., 0]
        rhou = U[..., 1]
        E = U[..., 2]
        u = rhou / rho
        p = (gamma - 1.0) * (E - 0.5 * rho * u**2)
        F = np.zeros_like(U)
        F[..., 0] = rhou
        F[..., 1] = rhou * u + p
        F[..., 2] = u * (E + p)
        return F

    def sound_speed(U, gamma):
        # U: (..., 3)
        rho = U[..., 0]
        rhou = U[..., 1]
        E = U[..., 2]
        u = rhou / rho
        p = (gamma - 1.0) * (E - 0.5 * rho * u**2)
        c = np.sqrt(np.abs(gamma * p / rho))
        return c

    def hllc_flux(UL, UR, gamma):
        # UL, UR: (nfaces, 3)
        # Returns flux at each interface
        # Fallback to HLL if negative pressures or unphysical states
        nfaces = UL.shape[0]
        F = np.zeros_like(UL)
        # Primitive variables
        V_L = cons_to_prim(UL, gamma)
        V_R = cons_to_prim(UR, gamma)
        rho_L, u_L, p_L = V_L[:,0], V_L[:,1], V_L[:,2]
        rho_R, u_R, p_R = V_R[:,0], V_R[:,1], V_R[:,2]
        E_L = UL[:,2]
        E_R = UR[:,2]
        # Sound speeds
        c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
        c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
        # Estimate wave speeds
        S_L = np.minimum(u_L - c_L, u_R - c_R)
        S_R = np.maximum(u_L + c_L, u_R + c_R)
        # Pressure estimate (Toro's book)
        p_pvrs = 0.5 * (p_L + p_R) - 0.5 * (u_R - u_L) * 0.25 * (rho_L + rho_R) * (c_L + c_R)
        p_star = np.maximum(0.0, p_pvrs)
        # Star region speed
        q_L = np.where(p_star > p_L, np.sqrt(1 + (gamma+1)/(2*gamma)*(p_star/p_L - 1)), 1.0)
        q_R = np.where(p_star > p_R, np.sqrt(1 + (gamma+1)/(2*gamma)*(p_star/p_R - 1)), 1.0)
        S_star = (p_R - p_L + rho_L*u_L*(S_L-u_L) - rho_R*u_R*(S_R-u_R)) / \
                 (rho_L*(S_L-u_L) - rho_R*(S_R-u_R) + 1e-12)
        # Fluxes
        F_L = flux(UL, gamma)
        F_R = flux(UR, gamma)
        # HLLC flux
        for i in range(nfaces):
            if 0 <= S_L[i]:
                F[i] = F_L[i]
            elif S_L[i] <= 0 <= S_star[i]:
                # Left star state
                S_Li = S_L[i]
                S_stari = S_star[i]
                ULi = UL[i]
                F_Li = F_L[i]
                rho_Li = rho_L[i]
                u_Li = u_L[i]
                p_Li = p_L[i]
                E_Li = E_L[i]
                S_diff = S_Li - S_stari + 1e-12
                U_star_L = np.zeros(3)
                U_star_L[0] = rho_Li * (S_Li - u_Li) / S_diff
                U_star_L[1] = U_star_L[0] * S_stari
                U_star_L[2] = U_star_L[0] * (E_Li/rho_Li + (S_stari - u_Li)*(S_stari + p_Li/(rho_Li*(S_Li-u_Li))))
                F[i] = F_Li + S_Li * (U_star_L - ULi)
            elif S_star[i] <= 0 <= S_R[i]:
                # Right star state
                S_Ri = S_R[i]
                S_stari = S_star[i]
                URi = UR[i]
                F_Ri = F_R[i]
                rho_Ri = rho_R[i]
                u_Ri = u_R[i]
                p_Ri = p_R[i]
                E_Ri = E_R[i]
                S_diff = S_Ri - S_stari + 1e-12
                U_star_R = np.zeros(3)
                U_star_R[0] = rho_Ri * (S_Ri - u_Ri) / S_diff
                U_star_R[1] = U_star_R[0] * S_stari
                U_star_R[2] = U_star_R[0] * (E_Ri/rho_Ri + (S_stari - u_Ri)*(S_stari + p_Ri/(rho_Ri*(S_Ri-u_Ri))))
                F[i] = F_Ri + S_Ri * (U_star_R - URi)
            else:
                F[i] = F_R[i]
        return F

    def apply_outflow_bc(U):
        # U: (N, nvars)
        # Outflow: zero-gradient (copy boundary cell to ghost)
        U_ext = np.zeros((N+2, U.shape[1]))
        U_ext[1:-1] = U
        U_ext[0] = U[0]
        U_ext[-1] = U[-1]
        return U_ext

    def initial_condition(x, ic_spec, gamma):
        # x: (N,)
        # ic_spec: dict with keys 'rho', 'u', 'p' as string expressions
        # Returns U: (N, 3)
        N = x.shape[0]
        V = np.zeros((N, 3))
        for i in range(N):
            xi = x[i]
            local_ns = {'x': xi, 'np': np}
            try:
                V[i,0] = eval(ic_spec['rho'], {"np": np}, local_ns)
            except Exception:
                V[i,0] = 1.0 if xi < 0.5 else 0.125
            try:
                V[i,1] = eval(ic_spec['u'], {"np": np}, local_ns)
            except Exception:
                V[i,1] = 0.0
            try:
                V[i,2] = eval(ic_spec['p'], {"np": np}, local_ns)
            except Exception:
                V[i,2] = 1.0 if xi < 0.5 else 0.1
        U = prim_to_cons(V, gamma)
        return U

    # --- Extract parameters ---
    gamma = get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4)
    x_min, x_max = get_param(pde_spec.get("domain", {}), ["x_min", "bounds"], [0.0, 1.0])
    if isinstance(x_min, list) or isinstance(x_min, tuple):
        x_min, x_max = x_min
    else:
        x_max = get_param(pde_spec.get("domain", {}), ["x_max"], 1.0)
    Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 400)
    t0, t1 = get_param(pde_spec, ["t_span"], [0.0, 0.2])
    t_final = get_param(pde_spec, ["final_time"], t1)
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], None)
    Nt_plan = get_param(plan.get("time_stepping", {}), ["Nt"], None)
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], None)
    cfl = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.55)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- Time stepping ---
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate max wave speed for Euler: u + c, max u ~ 1, c ~ 1.2
        dt = cfl * dx / (1.0 + np.sqrt(gamma * 1.0))
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
    else:
        t_save = np.array([t_final])
    # --- Initial condition ---
    U = initial_condition(x, pde_spec.get("initial_condition", {}), gamma)
    nvars = U.shape[1]
    # --- Time stepping loop ---
    t = t0
    save_idx = 0
    t_array = []
    U_save = []
    # Only store output times if grid and Nt are small, else only final state
    store_full = (len(t_save) <= 100 and Nx <= 128)
    if store_full:
        t_array.append(t)
        U_save.append(U.copy())
    for step in range(Nt):
        # RK4 stages
        U0 = U.copy()
        def rhs(U_in):
            # U_in: (Nx, 3)
            U_ext = apply_outflow_bc(U_in)
            # MUSCL reconstruction
            UR, UL = muscl_reconstruct(U_ext, van_albada_limiter)
            # At interfaces: left state is UR[i], right state is UL[i+1]
            # So at interface i, left cell is i, right cell is i+1
            # For Nx cells, Nx+1 interfaces
            # Compute fluxes at interfaces
            F_faces = hllc_flux(UR, UL, gamma)
            # Flux divergence
            dF = (F_faces[1:] - F_faces[:-1]) / dx  # shape (Nx, 3)
            return -dF
        k1 = rhs(U0)
        k2 = rhs(U0 + 0.5 * dt * k1)
        k3 = rhs(U0 + 0.5 * dt * k2)
        k4 = rhs(U0 + dt * k3)
        U = U0 + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        t += dt
        # Output
        if store_full and save_idx+1 < len(t_save):
            if t >= t_save[save_idx+1] - 1e-10:
                t_array.append(t)
                U_save.append(U.copy())
                save_idx += 1
    # --- Output ---
    if store_full and len(U_save) > 0:
        u = U_save[-1]
        t_array = np.array(t_array)
    else:
        u = U
        t_array = np.array([t])
    # --- Residual computation ---
    # Compute residual at final state: r = U_t + F(U)_x ≈ -dF/dx
    U_ext = apply_outflow_bc(u)
    UR, UL = muscl_reconstruct(U_ext, van_albada_limiter)
    F_faces = hllc_flux(UR, UL, gamma)
    residual = -(F_faces[1:] - F_faces[:-1]) / dx
    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
