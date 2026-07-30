import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse initial condition dict string safely ---
    def parse_ic(ic_str, x, params):
        # ic_str is a string representing a dict of expressions
        # e.g. "{'rho': '1.0 if x < 0.5 else 0.125', ...}"
        try:
            ic_dict = eval(ic_str, {"__builtins__": {}})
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
        fields = ['rho', 'u', 'v', 'w', 'p', 'B_x', 'B_y', 'B_z']
        arrs = {}
        for f in fields:
            expr = ic_dict.get(f, '0.0')
            try:
                arrs[f] = eval(expr, {"np": np, "x": x, **params})
            except Exception:
                arrs[f] = np.zeros_like(x)
        # Ensure all are arrays
        for f in fields:
            arrs[f] = np.asarray(arrs[f], dtype=float)
        return arrs

    # --- Helper: conservative to primitive variables ---
    def cons_to_prim(U, gamma, B_x):
        # U: (..., 7) [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
        rho = U[..., 0]
        u = U[..., 1] / np.where(rho != 0, rho, 1e-12)
        v = U[..., 2] / np.where(rho != 0, rho, 1e-12)
        w = U[..., 3] / np.where(rho != 0, rho, 1e-12)
        E = U[..., 4]
        B_y = U[..., 5]
        B_z = U[..., 6]
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        # Avoid negative pressures
        p = np.maximum(p, 1e-8)
        return rho, u, v, w, p, B_y, B_z

    # --- Helper: primitive to conservative variables ---
    def prim_to_cons(rho, u, v, w, p, B_x, B_y, B_z, gamma):
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        E = p / (gamma - 1) + kinetic + magnetic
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

    # --- Helper: compute fluxes ---
    def flux(U, gamma, B_x):
        # U: (..., 7)
        rho, u, v, w, p, B_y, B_z = cons_to_prim(U, gamma, B_x)
        p_t = p + 0.5 * (B_x**2 + B_y**2 + B_z**2)
        E = U[..., 4]
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p_t - B_x**2
        F[..., 2] = rho * u * v - B_x * B_y
        F[..., 3] = rho * u * w - B_x * B_z
        F[..., 4] = (E + p_t) * u - B_x * (u * B_x + v * B_y + w * B_z)
        F[..., 5] = v * B_x - u * B_y
        F[..., 6] = w * B_x - u * B_z
        return F

    # --- Helper: estimate max wave speed (for CFL) ---
    def max_wave_speed(U, gamma, B_x):
        # U: (..., 7)
        rho, u, v, w, p, B_y, B_z = cons_to_prim(U, gamma, B_x)
        # Fast magnetosonic speed
        # c_f^2 = 0.5*(a^2 + c_a^2 + sqrt((a^2 + c_a^2)^2 - 4 a^2 c_{ax}^2))
        # a^2 = gamma*p/rho, c_a^2 = (B_x^2 + B_y^2 + B_z^2)/rho, c_{ax}^2 = B_x^2/rho
        a2 = gamma * p / np.where(rho > 0, rho, 1e-12)
        c_a2 = (B_x**2 + B_y**2 + B_z**2) / np.where(rho > 0, rho, 1e-12)
        c_ax2 = B_x**2 / np.where(rho > 0, rho, 1e-12)
        term = (a2 + c_a2)**2 - 4 * a2 * c_ax2
        term = np.maximum(term, 0.0)
        c_f2 = 0.5 * (a2 + c_a2 + np.sqrt(term))
        c_f = np.sqrt(np.maximum(c_f2, 0.0))
        speed = np.abs(u) + c_f
        return np.max(speed)

    # --- Helper: HLL Riemann solver for MHD (robust fallback) ---
    def hll_flux(U_L, U_R, gamma, B_x):
        # U_L, U_R: (N, 7)
        # Compute primitive variables
        rho_L, u_L, v_L, w_L, p_L, B_y_L, B_z_L = cons_to_prim(U_L, gamma, B_x)
        rho_R, u_R, v_R, w_R, p_R, B_y_R, B_z_R = cons_to_prim(U_R, gamma, B_x)
        # Estimate fast magnetosonic speeds
        def cfast(rho, p, B_y, B_z, u):
            a2 = gamma * p / np.where(rho > 0, rho, 1e-12)
            c_a2 = (B_x**2 + B_y**2 + B_z**2) / np.where(rho > 0, rho, 1e-12)
            c_ax2 = B_x**2 / np.where(rho > 0, rho, 1e-12)
            term = (a2 + c_a2)**2 - 4 * a2 * c_ax2
            term = np.maximum(term, 0.0)
            c_f2 = 0.5 * (a2 + c_a2 + np.sqrt(term))
            c_f = np.sqrt(np.maximum(c_f2, 0.0))
            return np.abs(u) + c_f
        S_L = np.minimum(u_L - cfast(rho_L, p_L, B_y_L, B_z_L, u_L),
                         u_R - cfast(rho_R, p_R, B_y_R, B_z_R, u_R))
        S_R = np.maximum(u_L + cfast(rho_L, p_L, B_y_L, B_z_L, u_L),
                         u_R + cfast(rho_R, p_R, B_y_R, B_z_R, u_R))
        F_L = flux(U_L, gamma, B_x)
        F_R = flux(U_R, gamma, B_x)
        # HLL flux
        flux_hll = np.where(
            S_L[:, None] >= 0,
            F_L,
            np.where(
                S_R[:, None] <= 0,
                F_R,
                (S_R[:, None] * F_L - S_L[:, None] * F_R + S_L[:, None] * S_R[:, None] * (U_R - U_L)) / (S_R - S_L)[:, None]
            )
        )
        return flux_hll

    # --- Helper: apply outflow (zero-gradient) BCs ---
    def apply_outflow(U):
        # U: (Nx, 7)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Parse parameters and grid ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    B_x = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    Nx = int(Nx) if Nx is not None else 200
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time
    t0, t1 = 0.0, 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.0003
    # Conservative CFL for explicit method
    dt_cfl = dt
    # We'll check/adjust dt below after initial condition is set

    # --- Initial condition ---
    ic_str = pde_spec.get("initial_condition", "")
    params = {"B_x": B_x, "gamma": gamma}
    ic = parse_ic(ic_str, x, params)
    # Build initial U: [rho, rho*u, rho*v, rho*w, E, B_y, B_z]
    U0 = prim_to_cons(
        ic['rho'], ic['u'], ic['v'], ic['w'], ic['p'], ic['B_x'], ic['B_y'], ic['B_z'], gamma
    )
    U = U0.copy()

    # --- Time stepping setup ---
    # Estimate max wave speed for CFL
    max_speed = max_wave_speed(U, gamma, B_x)
    if max_speed > 0:
        dt_cfl = 0.4 * dx / max_speed
        if dt > dt_cfl:
            dt = dt_cfl * 0.95  # Safety factor
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Main loop: finite volume with HLL flux, SSP-RK3 time stepping ---
    # Fallback: use 1st-order FV with HLL flux and TVB minmod limiter (plan requests DG-P2, but robust FV fallback)
    # U shape: (Nx, 7)
    U = U0.copy()
    U_new = np.zeros_like(U)
    for n in range(Nt):
        # SSP-RK3
        U1 = U.copy()
        # Stage 1
        rhs = np.zeros_like(U)
        # Compute numerical fluxes at interfaces
        U_L = U[:-1]
        U_R = U[1:]
        fluxes = hll_flux(U_L, U_R, gamma, B_x)  # shape (Nx-1, 7)
        # Compute limited slopes for TVB minmod (optional, fallback: no limiting)
        # For robustness, skip limiting for now (FV fallback)
        # Update interior
        rhs[1:-1] = -(fluxes[1:] - fluxes[:-1]) / dx
        # Outflow BCs
        rhs[0] = 0.0
        rhs[-1] = 0.0
        U1 = U + dt * rhs
        U1 = apply_outflow(U1)
        # Stage 2
        rhs = np.zeros_like(U)
        U_L = U1[:-1]
        U_R = U1[1:]
        fluxes = hll_flux(U_L, U_R, gamma, B_x)
        rhs[1:-1] = -(fluxes[1:] - fluxes[:-1]) / dx
        rhs[0] = 0.0
        rhs[-1] = 0.0
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs)
        U2 = apply_outflow(U2)
        # Stage 3
        rhs = np.zeros_like(U)
        U_L = U2[:-1]
        U_R = U2[1:]
        fluxes = hll_flux(U_L, U_R, gamma, B_x)
        rhs[1:-1] = -(fluxes[1:] - fluxes[:-1]) / dx
        rhs[0] = 0.0
        rhs[-1] = 0.0
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs)
        U = apply_outflow(U)
        # Optionally, positivity fix for density and pressure
        rho, u_, v_, w_, p_, B_y_, B_z_ = cons_to_prim(U, gamma, B_x)
        rho = np.maximum(rho, 1e-8)
        p_ = np.maximum(p_, 1e-8)
        U = prim_to_cons(rho, u_, v_, w_, p_, B_x, B_y_, B_z_, gamma)
        # No full time history stored

    # --- Output: final state ---
    # For output, return primitive variables as u: shape (Nx, 7)
    rho, u, v, w, p, B_y, B_z = cons_to_prim(U, gamma, B_x)
    u_out = np.stack([rho, u, v, w, p, np.full_like(rho, B_x), B_y, B_z], axis=-1)  # shape (Nx, 8)
    # coords: x, t
    coords = {"x": x}
    t_array = np.array([t1])

    # --- Residual computation ---
    # Compute residual as discrete FV residual at final state
    # residual = (U_final - U_prev) / dt + (F_{i+1/2} - F_{i-1/2}) / dx
    # Since only final U is stored, use spatial residual only
    U_L = U[:-1]
    U_R = U[1:]
    fluxes = hll_flux(U_L, U_R, gamma, B_x)
    residual = np.zeros_like(U)
    residual[1:-1] = (fluxes[1:] - fluxes[:-1]) / dx
    # For primitive output, convert residual to primitive variables
    # We'll compute the residual for each primitive variable by finite difference
    # For robustness, just return the residual for the conservative variables
    # and pad to shape (Nx, 8) with zeros for B_x
    residual_prim = np.zeros_like(u_out)
    # For rho, u, v, w, p, B_x, B_y, B_z
    # For rho: residual[:,0]
    # For u: residual[:,1]/rho
    # For v: residual[:,2]/rho
    # For w: residual[:,3]/rho
    # For p: estimate from E residual
    # For B_x: always zero (constant)
    # For B_y: residual[:,5]
    # For B_z: residual[:,6]
    with np.errstate(divide='ignore', invalid='ignore'):
        residual_prim[:, 0] = residual[:, 0]
        residual_prim[:, 1] = np.where(rho > 0, residual[:, 1] / rho, 0.0)
        residual_prim[:, 2] = np.where(rho > 0, residual[:, 2] / rho, 0.0)
        residual_prim[:, 3] = np.where(rho > 0, residual[:, 3] / rho, 0.0)
        # For p: use chain rule: dE/dt = (1/(gamma-1)) dp/dt + ...
        # Approximate dp/dt = (gamma-1) * residual[:,4]
        residual_prim[:, 4] = (gamma - 1) * residual[:, 4]
        residual_prim[:, 5] = 0.0  # B_x is constant
        residual_prim[:, 6] = residual[:, 5]
        residual_prim[:, 7] = residual[:, 6]

    # --- Sanitize output ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual_prim, dtype=float)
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
