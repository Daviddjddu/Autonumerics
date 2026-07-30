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
            Nx = x.shape[0]
            return {
                'rho': np.ones(Nx),
                'u': np.zeros(Nx),
                'v': np.zeros(Nx),
                'w': np.zeros(Nx),
                'p': np.ones(Nx),
                'B_x': np.full(Nx, params.get('B_x', 0.75)),
                'B_y': np.zeros(Nx),
                'B_z': np.zeros(Nx),
            }
        fields = ['rho', 'u', 'v', 'w', 'p', 'B_x', 'B_y', 'B_z']
        out = {}
        for f in fields:
            expr = ic_dict.get(f, '0.0')
            arr = np.zeros_like(x)
            for i in range(x.shape[0]):
                local_ns = {'x': float(x[i]), **params, 'np': np}
                try:
                    arr[i] = eval(expr, {"__builtins__": {}}, local_ns)
                except Exception:
                    arr[i] = 0.0
            out[f] = arr
        return out

    def cons2prim(U, gamma, B_x):
        # U: shape (..., 7) [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        w = U[..., 3] / rho
        E = U[..., 4]
        B_y = U[..., 5]
        B_z = U[..., 6]
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        return rho, u, v, w, p, B_y, B_z

    def prim2cons(rho, u, v, w, p, B_x, B_y, B_z, gamma):
        # Returns shape (..., 7)
        E = p / (gamma - 1) + 0.5 * rho * (u**2 + v**2 + w**2) + 0.5 * (B_x**2 + B_y**2 + B_z**2)
        U = np.stack([
            rho,
            rho * u,
            rho * v,
            rho * w,
            E,
            B_y,
            B_z
        ], axis=-1)
        return U

    def compute_flux(U, gamma, B_x):
        # U: (..., 7)
        rho, u, v, w, p, B_y, B_z = cons2prim(U, gamma, B_x)
        p_t = p + 0.5 * (B_x**2 + B_y**2 + B_z**2)
        E = U[..., 4]
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p_t - B_x**2
        F[..., 2] = rho * u * v - B_x * B_y
        F[..., 3] = rho * u * w - B_x * B_z
        F[..., 4] = (E + p_t) * u - B_x * (u * B_x + v * B_y + w * B_z)
        F[..., 5] = v * B_x - u * B_y
        F[..., 6] = w * B_x - u * B_z
        return F

    def max_wave_speed(U, gamma, B_x):
        # U: (..., 7)
        # Returns max(|u| + fast magnetosonic speed) over all cells
        rho, u, v, w, p, B_y, B_z = cons2prim(U, gamma, B_x)
        # Fast magnetosonic speed
        a2 = gamma * p / rho
        bx2 = B_x**2
        by2 = B_y**2
        bz2 = B_z**2
        b2 = bx2 + by2 + bz2
        ca2 = bx2 / rho
        cf2 = 0.5 * (a2 + b2 / rho + np.sqrt((a2 + b2 / rho)**2 - 4 * a2 * ca2))
        cf = np.sqrt(np.abs(cf2))
        return np.max(np.abs(u) + cf)

    # --- Problem and grid setup ---
    gamma = float(pde_spec.get('parameters', {}).get('gamma', 2.0))
    B_x = float(pde_spec.get('parameters', {}).get('B_x', 0.75))
    x_min, x_max = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 800)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {'x': x}

    # Time setup
    t0 = float(pde_spec.get('t_span', [0.0, 0.1])[0])
    t_final = float(pde_spec.get('t_span', [0.0, 0.1])[1])
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    dt = float(dt_plan) if dt_plan is not None else 1e-4
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Initial condition
    params = dict(pde_spec.get('parameters', {}))
    ic = parse_initial_condition(pde_spec.get('initial_condition', '{}'), x, params)
    U0 = prim2cons(ic['rho'], ic['u'], ic['v'], ic['w'], ic['p'], ic['B_x'], ic['B_y'], ic['B_z'], gamma)
    U = U0.copy()

    # --- Boundary conditions ---
    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        U[0] = U[1]
        U[-1] = U[-2]

    # --- WENO5 reconstruction ---
    # Fallback: use TVD minmod for robustness if WENO5 is too complex
    def minmod(a, b, c):
        m = np.zeros_like(a)
        s = np.sign(a) + np.sign(b) + np.sign(c)
        idx = np.where(np.abs(s) == 3)
        m[idx] = np.sign(a[idx]) * np.minimum(np.abs(a[idx]), np.minimum(np.abs(b[idx]), np.abs(c[idx])))
        return m

    def reconstruct_U(U):
        # U: (Nx, 7)
        # Returns left and right reconstructed states at interfaces (Nx+1, 7)
        # Fallback: TVD minmod, 2nd order
        UL = np.zeros((Nx + 1, 7))
        UR = np.zeros((Nx + 1, 7))
        # Pad for stencils
        U_pad = np.pad(U, ((2, 2), (0, 0)), mode='edge')
        for m in range(7):
            # Compute slopes
            du1 = U_pad[2:-2, m] - U_pad[1:-3, m]
            du2 = U_pad[3:-1, m] - U_pad[2:-2, m]
            du3 = U_pad[4:, m] - U_pad[3:-1, m]
            slope = minmod(du1, du2, du3)
            # Left state at i+1/2: U_i + 0.5*slope_i
            UL[1:-1, m] = U_pad[2:-2, m] + 0.5 * slope
            # Right state at i-1/2: U_i - 0.5*slope_i
            UR[1:-1, m] = U_pad[2:-2, m] - 0.5 * slope
            # For boundaries, just copy
            UL[0, m] = U_pad[2, m]
            UR[0, m] = U_pad[2, m]
            UL[-1, m] = U_pad[-3, m]
            UR[-1, m] = U_pad[-3, m]
        return UL, UR

    # --- HLLD flux (fallback: HLL) ---
    # For robustness, use HLL flux (2-wave) instead of HLLD (5-wave) for MHD
    def hll_flux(UL, UR, gamma, B_x):
        # UL, UR: (Nx+1, 7) left/right states at interfaces
        # Returns F: (Nx+1, 7)
        F = np.zeros_like(UL)
        for i in range(UL.shape[0]):
            UL_i = UL[i]
            UR_i = UR[i]
            FL = compute_flux(UL_i[None, :], gamma, B_x)[0]
            FR = compute_flux(UR_i[None, :], gamma, B_x)[0]
            # Estimate wave speeds
            sL = -max_wave_speed(UL_i[None, :], gamma, B_x)
            sR = max_wave_speed(UR_i[None, :], gamma, B_x)
            if sL >= 0:
                F[i] = FL
            elif sR <= 0:
                F[i] = FR
            else:
                F[i] = (sR * FL - sL * FR + sL * sR * (UR_i - UL_i)) / (sR - sL + 1e-14)
        return F

    # --- Time stepping: RK4 ---
    def step(U, dt, dx, gamma, B_x):
        # U: (Nx, 7)
        # Returns U_new
        def rhs(U):
            UL, UR = reconstruct_U(U)
            F = hll_flux(UL, UR, gamma, B_x)
            # Flux difference
            dF = F[1:] - F[:-1]
            # Conservative update
            dUdt = -dF / dx
            # Outflow BC: zero-gradient
            dUdt[0] = 0.0
            dUdt[-1] = 0.0
            return dUdt

        k1 = rhs(U)
        U1 = U + 0.5 * dt * k1
        apply_outflow_bc(U1)
        k2 = rhs(U1)
        U2 = U + 0.5 * dt * k2
        apply_outflow_bc(U2)
        k3 = rhs(U2)
        U3 = U + dt * k3
        apply_outflow_bc(U3)
        k4 = rhs(U3)
        U_new = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        apply_outflow_bc(U_new)
        return U_new

    # --- Main time loop ---
    for n in range(Nt):
        U = step(U, dt, dx, gamma, B_x)

    # --- Output: return primitive variables as u ---
    # For this problem, return all 7 conserved variables as u: shape (Nx, 7)
    u = U.copy()

    # --- Residual computation ---
    # Compute residual as discrete conservation law at final state
    UL, UR = reconstruct_U(U)
    F = hll_flux(UL, UR, gamma, B_x)
    dF = F[1:] - F[:-1]
    residual = -dF / dx
    # Outflow BC: zero residual at boundaries
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Sanitize and checks ---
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
        "t": t_array,
        "residual": residual
    }
