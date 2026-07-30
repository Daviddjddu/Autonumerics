import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_exprs, x, params):
        ic = {}
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        for key, expr in ic_exprs.items():
            try:
                ic[key] = eval(expr, {"__builtins__": {}}, safe_dict)
            except Exception:
                ic[key] = np.zeros_like(x)
        return ic

    def cons2prim(U, gamma, Bx):
        # U: (..., 7)
        rho = U[..., 0]
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        u = U[..., 1] / rho_safe
        v = U[..., 2] / rho_safe
        w = U[..., 3] / rho_safe
        By = U[..., 5]
        Bz = U[..., 6]
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        p = (U[..., 4] - kinetic - magnetic) * (gamma - 1.0)
        return rho, u, v, w, p, Bx, By, Bz

    def prim2cons(rho, u, v, w, p, Bx, By, Bz, gamma):
        # All input arrays must have the same shape
        # Bx is a scalar, others are arrays
        shape = np.shape(rho)
        Bx_arr = np.full(shape, Bx)
        E = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2 + w**2) + 0.5 * (Bx_arr**2 + By**2 + Bz**2)
        U = np.empty(shape + (7,), dtype=float)
        U[..., 0] = rho
        U[..., 1] = rho * u
        U[..., 2] = rho * v
        U[..., 3] = rho * w
        U[..., 4] = E
        U[..., 5] = By
        U[..., 6] = Bz
        return U

    def flux(U, gamma, Bx):
        rho, u, v, w, p, Bx, By, Bz = cons2prim(U, gamma, Bx)
        pt = p + 0.5 * (Bx**2 + By**2 + Bz**2)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + pt - Bx**2
        F[..., 2] = rho * u * v - Bx * By
        F[..., 3] = rho * u * w - Bx * Bz
        F[..., 4] = (U[..., 4] + pt) * u - Bx * (u*Bx + v*By + w*Bz)
        F[..., 5] = v * Bx - u * By
        F[..., 6] = w * Bx - u * Bz
        return F

    def max_wave_speed(U, gamma, Bx):
        rho, u, v, w, p, Bx, By, Bz = cons2prim(U, gamma, Bx)
        small_rho = np.maximum(rho, 1e-8)
        a2 = gamma * np.maximum(p, 0.0) / small_rho
        Bx2 = Bx**2
        By2 = By**2
        Bz2 = Bz**2
        B2 = Bx2 + By2 + Bz2
        b2 = B2 / small_rho
        term = (a2 + b2)**2 - 4 * a2 * Bx2 / small_rho
        term = np.maximum(term, 0.0)
        cf2 = 0.5 * (a2 + b2 + np.sqrt(term))
        cf = np.sqrt(np.maximum(cf2, 0.0))
        return np.abs(u) + cf

    def hll_flux(U_L, U_R, gamma, Bx):
        F_L = flux(U_L, gamma, Bx)
        F_R = flux(U_R, gamma, Bx)
        s_L = max_wave_speed(U_L, gamma, Bx)
        s_R = max_wave_speed(U_R, gamma, Bx)
        sL = np.minimum(0.0, np.minimum(s_L, s_R))
        sR = np.maximum(0.0, np.maximum(s_L, s_R))
        denom = sR - sL + 1e-12
        F_hll = (sR[..., None] * F_L - sL[..., None] * F_R + sR[..., None] * sL[..., None] * (U_R - U_L)) / denom[..., None]
        mask_L = sL >= 0
        mask_R = sR <= 0
        F = np.where(mask_L[..., None], F_L, np.where(mask_R[..., None], F_R, F_hll))
        return F

    # --- Problem parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    Bx = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 600)
    t0, t1 = pde_spec.get("t_span", [0.0, 0.1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.00015)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # --- Initial condition ---
    try:
        ic_exprs = eval(pde_spec.get("initial_condition", "{}"), {"__builtins__": {}})
    except Exception:
        ic_exprs = {}
    params = {"gamma": gamma, "B_x": Bx}
    ic = parse_initial_condition(ic_exprs, x, params)
    for key in ['rho', 'u', 'v', 'w', 'p', 'B_x', 'B_y', 'B_z']:
        if key not in ic:
            ic[key] = np.zeros_like(x)
    rho0 = np.asarray(ic['rho'], dtype=float)
    u0 = np.asarray(ic['u'], dtype=float)
    v0 = np.asarray(ic['v'], dtype=float)
    w0 = np.asarray(ic['w'], dtype=float)
    p0 = np.asarray(ic['p'], dtype=float)
    By0 = np.asarray(ic['B_y'], dtype=float)
    Bz0 = np.asarray(ic['B_z'], dtype=float)
    # Bx is constant scalar
    U0 = prim2cons(rho0, u0, v0, w0, p0, Bx, By0, Bz0, gamma)  # shape (Nx, 7)

    # --- Time stepping ---
    maxspeed0 = np.max(max_wave_speed(U0, gamma, Bx))
    cfl = 0.4
    dt_cfl = cfl * dx / (maxspeed0 + 1e-8)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    U = U0.copy()
    # Preallocate interface arrays for flux computation
    UL = np.zeros((Nx+1, 7))
    UR = np.zeros((Nx+1, 7))

    def apply_bc(U):
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    for n in range(Nt):
        # SSP-RK3
        # Stage 1
        U1 = U.copy()
        UL[1:-1] = U[:-1]
        UR[1:-1] = U[1:]
        UL[0] = U[0]
        UR[0] = U[0]
        UL[-1] = U[-1]
        UR[-1] = U[-1]
        F = hll_flux(UL, UR, gamma, Bx)
        res = -(F[1:] - F[:-1]) / dx
        U1 = apply_bc(U + dt * res)
        # Stage 2
        UL[1:-1] = U1[:-1]
        UR[1:-1] = U1[1:]
        UL[0] = U1[0]
        UR[0] = U1[0]
        UL[-1] = U1[-1]
        UR[-1] = U1[-1]
        F = hll_flux(UL, UR, gamma, Bx)
        res = -(F[1:] - F[:-1]) / dx
        U2 = apply_bc(0.75*U + 0.25*(U1 + dt*res))
        # Stage 3
        UL[1:-1] = U2[:-1]
        UR[1:-1] = U2[1:]
        UL[0] = U2[0]
        UR[0] = U2[0]
        UL[-1] = U2[-1]
        UR[-1] = U2[-1]
        F = hll_flux(UL, UR, gamma, Bx)
        res = -(F[1:] - F[:-1]) / dx
        U = apply_bc((1.0/3.0)*U + (2.0/3.0)*(U2 + dt*res))
        # Enforce positivity
        rho, u, v, w, p, Bx_, By, Bz = cons2prim(U, gamma, Bx)
        U[..., 0] = np.maximum(rho, 1e-8)
        U[..., 4] = np.maximum(U[..., 4], 1e-8)

    u = U.copy()  # shape (Nx, 7)
    coords = {"x": x}
    t = np.array([t_array[-1]])

    # --- Residual computation ---
    UL[1:-1] = u[:-1]
    UR[1:-1] = u[1:]
    UL[0] = u[0]
    UR[0] = u[0]
    UL[-1] = u[-1]
    UR[-1] = u[-1]
    F = hll_flux(UL, UR, gamma, Bx)
    residual = -(F[1:] - F[:-1]) / dx  # shape (Nx, 7)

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
        "t": t,
        "residual": residual
    }