import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 100))
    t0, t1 = pde_spec.get("t_span", [0.0, 0.2])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    CFL = float(plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5))

    # --- Grid setup ---
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Initial condition ---
    # For x < 1/6 + y/sqrt(3): post-shock; else pre-shock
    x_shock = 1.0/6.0 + Y/np.sqrt(3)
    mask_post = X < x_shock
    mask_pre = ~mask_post

    # Post-shock state
    rho_post = 8.0
    u_post = 8.25 * np.cos(np.pi/6)
    v_post = -8.25 * np.sin(np.pi/6)
    p_post = 116.5

    # Pre-shock state
    rho_pre = 1.4
    u_pre = 0.0
    v_pre = 0.0
    p_pre = 1.0

    # Allocate conserved variables: U = [rho, rho*u, rho*v, E]
    U = np.zeros((Nx, Ny, 4), dtype=float)
    # Set initial condition
    U[..., 0][mask_post] = rho_post
    U[..., 1][mask_post] = rho_post * u_post
    U[..., 2][mask_post] = rho_post * v_post
    E_post = p_post/(gamma-1) + 0.5*rho_post*(u_post**2 + v_post**2)
    U[..., 3][mask_post] = E_post

    U[..., 0][mask_pre] = rho_pre
    U[..., 1][mask_pre] = rho_pre * u_pre
    U[..., 2][mask_pre] = rho_pre * v_pre
    E_pre = p_pre/(gamma-1) + 0.5*rho_pre*(u_pre**2 + v_pre**2)
    U[..., 3][mask_pre] = E_pre

    # --- Helper functions ---
    def cons_to_prim(U):
        # U: (..., 4)
        rho = U[..., 0]
        u = U[..., 1] / np.maximum(rho, 1e-12)
        v = U[..., 2] / np.maximum(rho, 1e-12)
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
        p = np.maximum(p, 1e-8)
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p):
        U = np.zeros(rho.shape + (4,), dtype=float)
        U[..., 0] = rho
        U[..., 1] = rho * u
        U[..., 2] = rho * v
        U[..., 3] = p/(gamma-1) + 0.5*rho*(u**2 + v**2)
        return U

    def flux_x(U):
        rho, u, v, p = cons_to_prim(U)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = (U[..., 3] + p) * u
        return F

    def flux_y(U):
        rho, u, v, p = cons_to_prim(U)
        G = np.zeros_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v**2 + p
        G[..., 3] = (U[..., 3] + p) * v
        return G

    def sound_speed(rho, u, v, p):
        return np.sqrt(gamma * p / np.maximum(rho, 1e-12))

    # --- MUSCL reconstruction with van Leer limiter ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-12)

    def muscl_reconstruct(U, axis):
        # U: (Nx, Ny, 4), axis=0 (x), axis=1 (y)
        # Returns left and right states at interfaces
        # shape: (Nx+1, Ny, 4) or (Nx, Ny+1, 4)
        if axis == 0:
            # x-direction
            dU = U[1:, :, :] - U[:-1, :, :]
            dU_p = np.zeros_like(U)
            dU_p[1:-1, :, :] = dU[:-1, :, :]
            dU_m = np.zeros_like(U)
            dU_m[1:-1, :, :] = dU[1:, :, :]
            r = np.zeros_like(U)
            mask = np.abs(dU_m[1:-1, :, :]) > 1e-12
            r[1:-1, :, :][mask] = dU_p[1:-1, :, :][mask] / (dU_m[1:-1, :, :][mask] + 1e-12)
            phi = van_leer_limiter(r)
            delta = 0.5 * phi * dU_m
            UL = U - delta
            UR = U + delta
            # Left state at i+1/2 is UR[i,:,:], right state is UL[i+1,:,:]
            UL_int = UR[:-1, :, :]
            UR_int = UL[1:, :, :]
            # Pad boundaries with first/last cell
            UL_int = np.concatenate([UL_int[:1, :, :], UL_int, UL_int[-1:, :, :]], axis=0)
            UR_int = np.concatenate([UR_int[:1, :, :], UR_int, UR_int[-1:, :, :]], axis=0)
            return UL_int, UR_int
        elif axis == 1:
            # y-direction
            dU = U[:, 1:, :] - U[:, :-1, :]
            dU_p = np.zeros_like(U)
            dU_p[:, 1:-1, :] = dU[:, :-1, :]
            dU_m = np.zeros_like(U)
            dU_m[:, 1:-1, :] = dU[:, 1:, :]
            r = np.zeros_like(U)
            mask = np.abs(dU_m[:, 1:-1, :]) > 1e-12
            r[:, 1:-1, :][mask] = dU_p[:, 1:-1, :][mask] / (dU_m[:, 1:-1, :][mask] + 1e-12)
            phi = van_leer_limiter(r)
            delta = 0.5 * phi * dU_m
            UL = U - delta
            UR = U + delta
            UL_int = UR[:, :-1, :]
            UR_int = UL[:, 1:, :]
            UL_int = np.concatenate([UL_int[:, :1, :], UL_int, UL_int[:, -1:, :]], axis=1)
            UR_int = np.concatenate([UR_int[:, :1, :], UR_int, UR_int[:, -1:, :]], axis=1)
            return UL_int, UR_int
        else:
            raise ValueError("axis must be 0 or 1")

    # --- HLLC Riemann solver (simplified, robust version) ---
    def hllc_flux(UL, UR, axis):
        # UL, UR: (N, M, 4) left/right states at interface
        # axis: 0 for x, 1 for y
        # Returns flux at interface: (N, M, 4)
        # For robustness, fallback to HLL if negative pressure/speed
        # Convert to primitive
        rhoL, uL, vL, pL = cons_to_prim(UL)
        rhoR, uR, vR, pR = cons_to_prim(UR)
        if axis == 0:
            unL = uL
            unR = uR
            vtL = vL
            vtR = vR
        else:
            unL = vL
            unR = vR
            vtL = uL
            vtR = uR
        EL = UL[..., 3]
        ER = UR[..., 3]
        aL = sound_speed(rhoL, uL, vL, pL)
        aR = sound_speed(rhoR, uR, vR, pR)
        # Estimate wave speeds
        SL = np.minimum(unL - aL, unR - aR)
        SR = np.maximum(unL + aL, unR + aR)
        # Pressure estimate (Toro's PVRS)
        pPV = 0.5*(pL + pR) - 0.5*(unR - unL)*0.5*(rhoL + rhoR)*0.5*(aL + aR)
        p_star = np.maximum(0.0, pPV)
        qL = np.where(p_star > pL, np.sqrt(1 + (gamma+1)/(2*gamma)*(p_star/pL - 1)), 1.0)
        qR = np.where(p_star > pR, np.sqrt(1 + (gamma+1)/(2*gamma)*(p_star/pR - 1)), 1.0)
        SL = np.minimum(unL - aL*qL, SL)
        SR = np.maximum(unR + aR*qR, SR)
        # Contact speed
        num = pR - pL + rhoL*unL*(SL - unL) - rhoR*unR*(SR - unR)
        den = rhoL*(SL - unL) - rhoR*(SR - unR)
        SM = np.where(np.abs(den) > 1e-12, (num/den), 0.5*(unL + unR))
        # Fluxes
        if axis == 0:
            FL = flux_x(UL)
            FR = flux_x(UR)
        else:
            FL = flux_y(UL)
            FR = flux_y(UR)
        # Star states
        def star_state(U, S, SM):
            rho, u, v, p = cons_to_prim(U)
            un = u if axis == 0 else v
            vt = v if axis == 0 else u
            E = U[..., 3]
            fac = rho * (S - un) / (S - SM + 1e-12)
            rho_star = fac
            un_star = SM
            vt_star = vt
            p_star = p + rho * (S - un) * (SM - un)
            E_star = ((S - un) * E - p * un + p_star * SM) / (S - SM + 1e-12)
            U_star = np.zeros_like(U)
            if axis == 0:
                U_star[..., 0] = rho_star
                U_star[..., 1] = rho_star * un_star
                U_star[..., 2] = rho_star * vt_star
            else:
                U_star[..., 0] = rho_star
                U_star[..., 1] = rho_star * vt_star
                U_star[..., 2] = rho_star * un_star
            U_star[..., 3] = E_star
            return U_star

        # HLLC flux
        flux = np.zeros_like(FL)
        # Case 1: S_L > 0
        maskL = SL >= 0
        flux[maskL] = FL[maskL]
        # Case 2: S_L <= 0 < S_M
        maskLstar = (SL < 0) & (SM >= 0)
        U_Lstar = star_state(UL, SL, SM)
        flux[maskLstar] = FL[maskLstar] + SL[maskLstar][..., None]*(U_Lstar[maskLstar] - UL[maskLstar])
        # Case 3: S_M <= 0 < S_R
        maskRstar = (SM < 0) & (SR > 0)
        U_Rstar = star_state(UR, SR, SM)
        flux[maskRstar] = FR[maskRstar] + SR[maskRstar][..., None]*(U_Rstar[maskRstar] - UR[maskRstar])
        # Case 4: S_R <= 0
        maskR = SR <= 0
        flux[maskR] = FR[maskR]
        # Fallback: if any NaN/Inf, use HLL flux
        bad = ~np.isfinite(flux)
        if np.any(bad):
            # HLL fallback
            flux[bad] = (SR[bad][..., None]*FL[bad] - SL[bad][..., None]*FR[bad] + SL[bad][..., None]*SR[bad][..., None]*(UR[bad] - UL[bad])) / (SR[bad] - SL[bad] + 1e-12)[..., None]
        return flux

    # --- Boundary conditions ---
    def apply_boundary(U, t):
        # Left: inflow (post-shock state)
        U[0, :, 0] = rho_post
        U[0, :, 1] = rho_post * u_post
        U[0, :, 2] = rho_post * v_post
        U[0, :, 3] = E_post
        # Right: outflow (zero-gradient)
        U[-1, :, :] = U[-2, :, :]
        # Bottom: reflective wall for x > 1/6, post-shock inflow for x <= 1/6
        for i in range(Nx):
            xval = x[i]
            if xval > 1.0/6.0:
                # Reflective: v -> -v, others same
                U[i, 0, 0] = U[i, 1, 0]
                U[i, 0, 1] = U[i, 1, 1]
                U[i, 0, 2] = -U[i, 1, 2]
                U[i, 0, 3] = U[i, 1, 3]
            else:
                # Post-shock inflow
                U[i, 0, 0] = rho_post
                U[i, 0, 1] = rho_post * u_post
                U[i, 0, 2] = rho_post * v_post
                U[i, 0, 3] = E_post
        # Top: time-dependent continuation of incident shock
        # For simplicity, use pre-shock state for x >= x_shock_top, post-shock for x < x_shock_top
        y_top = y[-1]
        x_shock_top = 1.0/6.0 + y_top/np.sqrt(3) + t * 10.0 * np.cos(np.pi/6)  # shock moves right at Mach 10
        for i in range(Nx):
            xval = x[i]
            if xval < x_shock_top:
                U[i, -1, 0] = rho_post
                U[i, -1, 1] = rho_post * u_post
                U[i, -1, 2] = rho_post * v_post
                U[i, -1, 3] = E_post
            else:
                U[i, -1, 0] = rho_pre
                U[i, -1, 1] = rho_pre * u_pre
                U[i, -1, 2] = rho_pre * v_pre
                U[i, -1, 3] = E_pre

    # --- Time step calculation (CFL) ---
    def compute_dt(U):
        rho, u, v, p = cons_to_prim(U)
        a = sound_speed(rho, u, v, p)
        max_speed = np.max(np.abs(u) + a) / dx + np.max(np.abs(v) + a) / dy
        if max_speed > 1e-12:
            dt_cfl = CFL / max_speed
        else:
            dt_cfl = dt_plan
        return min(dt_plan, dt_cfl, t_final - t_cur)

    # --- Time integration: SSP RK3 ---
    Nt = int(np.ceil((t_final - t0) / dt_plan))
    t_array = [t0]
    t_cur = t0
    U_cur = U.copy()
    while t_cur < t_final - 1e-12:
        dt = compute_dt(U_cur)
        if t_cur + dt > t_final:
            dt = t_final - t_cur
        # Stage 1
        apply_boundary(U_cur, t_cur)
        ULx, URx = muscl_reconstruct(U_cur, axis=0)
        ULy, URy = muscl_reconstruct(U_cur, axis=1)
        Fx = hllc_flux(ULx, URx, axis=0)
        Gy = hllc_flux(ULy, URy, axis=1)
        # Flux differences
        dF = (Fx[1:, :, :] - Fx[:-1, :, :]) / dx
        dG = (Gy[:, 1:, :] - Gy[:, :-1, :]) / dy
        RHS = - (np.pad(dF, ((0,1),(0,0),(0,0)), mode='edge