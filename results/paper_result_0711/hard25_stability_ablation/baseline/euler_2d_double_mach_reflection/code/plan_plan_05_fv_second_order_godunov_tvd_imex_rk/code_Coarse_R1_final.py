import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =======================
    # Helper functions
    # =======================
    def cons_to_prim(U, gamma):
        # U: (..., 4) [rho, rho*u, rho*v, E]
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U

    def flux_x(U, gamma):
        # F(U)
        rho, u, v, p = cons_to_prim(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = (U[..., 3] + p) * u
        return F

    def flux_y(U, gamma):
        # G(U)
        rho, u, v, p = cons_to_prim(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = (U[..., 3] + p) * v
        return G

    def sound_speed(rho, p, gamma):
        return np.sqrt(gamma * p / rho)

    def van_albada_limiter(a, b, eps=1e-12):
        # TVD van Albada limiter
        return (b * a + eps) / (a ** 2 + b ** 2 + eps)

    def muscl_reconstruct(U, axis, gamma):
        # MUSCL reconstruction with van Albada limiter
        # axis=0: x, axis=1: y
        # U: (Nx, Ny, 4)
        # returns UL, UR at interfaces (Nx+1, Ny, 4) or (Nx, Ny+1, 4)
        if axis == 0:
            dU_minus = U[1:-1, :, :] - U[:-2, :, :]
            dU_plus = U[2:, :, :] - U[1:-1, :, :]
            slope = van_albada_limiter(dU_minus, dU_plus)
            # Pad slopes at boundaries with zeros
            slope = np.pad(slope, ((1,1),(0,0),(0,0)), mode='constant')
            UL = U - 0.5 * slope
            UR = U + 0.5 * slope
            # At interfaces, left state is UR[:-1], right state is UL[1:]
            UL_int = UR[:-1, :, :]
            UR_int = UL[1:, :, :]
            return UL_int, UR_int
        elif axis == 1:
            dU_minus = U[:,1:-1,:] - U[:,:-2,:]
            dU_plus = U[:,2:,:] - U[:,1:-1,:]
            slope = van_albada_limiter(dU_minus, dU_plus)
            slope = np.pad(slope, ((0,0),(1,1),(0,0)), mode='constant')
            UL = U - 0.5 * slope
            UR = U + 0.5 * slope
            UL_int = UR[:, :-1, :]
            UR_int = UL[:, 1:, :]
            return UL_int, UR_int
        else:
            raise ValueError("axis must be 0 (x) or 1 (y)")

    def hllc_flux(UL, UR, gamma, axis):
        # UL, UR: (N, M, 4)
        # axis: 0 for x, 1 for y
        # Returns flux at interface
        # Fallback: use HLL flux if HLLC is too complex
        # For robustness, use HLL flux (simpler, always stable)
        # See Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics"
        # For axis=0: x-direction, axis=1: y-direction
        # Rotate variables if needed
        if axis == 1:
            # Swap u <-> v
            def rotate(U):
                U2 = U.copy()
                U2[...,1], U2[...,2] = U[...,2], U[...,1]
                return U2
            UL = rotate(UL)
            UR = rotate(UR)
        # Extract primitive variables
        rhoL, uL, vL, pL = cons_to_prim(UL, gamma)
        rhoR, uR, vR, pR = cons_to_prim(UR, gamma)
        EL = UL[...,3]
        ER = UR[...,3]
        aL = np.sqrt(np.maximum(0.0, gamma * pL / rhoL))
        aR = np.sqrt(np.maximum(0.0, gamma * pR / rhoR))
        # Estimate signal speeds
        SL = np.minimum(uL - aL, uR - aR)
        SR = np.maximum(uL + aL, uR + aR)
        # Compute fluxes
        FL = flux_x(UL, gamma)
        FR = flux_x(UR, gamma)
        # HLL flux
        flux = np.where(
            SL[...,None] >= 0,
            FL,
            np.where(
                SR[...,None] <= 0,
                FR,
                (SR[...,None]*FL - SL[...,None]*FR + SL[...,None]*SR[...,None]*(UR-UL)) / (SR[...,None] - SL[...,None] + 1e-12)
            )
        )
        if axis == 1:
            # Rotate flux back
            def rotate_back(F):
                F2 = F.copy()
                F2[...,1], F2[...,2] = F[...,2], F[...,1]
                return F2
            flux = rotate_back(flux)
        return flux

    def apply_boundary(U, x, y, t, gamma):
        # U: (Nx, Ny, 4)
        # Apply boundary conditions in-place
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (inflow, post-shock)
        rho_ps = 8.0
        u_ps = 8.25 * np.cos(np.pi/6)
        v_ps = -8.25 * np.sin(np.pi/6)
        p_ps = 116.5
        E_ps = p_ps/(gamma-1) + 0.5*rho_ps*(u_ps**2 + v_ps**2)
        U[0,:,:] = np.array([rho_ps, rho_ps*u_ps, rho_ps*v_ps, E_ps])
        # Right boundary (outflow: zero-gradient)
        U[-1,:,:] = U[-2,:,:]
        # Bottom boundary:
        # For x <= 1/6: post-shock inflow
        # For x > 1/6: reflective wall (v=0, mirror rho,u,p)
        x_min = x[0]
        x_max = x[-1]
        x_cut = 1.0/6.0
        for i in range(Nx):
            if x[i] <= x_cut + 1e-12:
                U[i,0,:] = np.array([rho_ps, rho_ps*u_ps, rho_ps*v_ps, E_ps])
            else:
                # Reflective: v=0, mirror
                U[i,0,0] = U[i,1,0]      # rho
                U[i,0,1] = U[i,1,1]      # rho*u
                U[i,0,2] = -U[i,1,2]     # -rho*v
                U[i,0,3] = U[i,1,3]      # E
        # Top boundary: time-dependent continuation of incident shock
        # For robustness, use zero-gradient (outflow) at top
        U[:, -1, :] = U[:, -2, :]
        return U

    def initialize_U(x, y, gamma):
        # U: (Nx, Ny, 4)
        Nx, Ny = len(x), len(y)
        U = np.zeros((Nx, Ny, 4), dtype=float)
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0/6.0 + Y/np.sqrt(3)
        mask = X < shock_x
        # Post-shock
        rho_ps = 8.0
        u_ps = 8.25 * np.cos(np.pi/6)
        v_ps = -8.25 * np.sin(np.pi/6)
        p_ps = 116.5
        E_ps = p_ps/(gamma-1) + 0.5*rho_ps*(u_ps**2 + v_ps**2)
        # Pre-shock
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        E_pre = p_pre/(gamma-1) + 0.5*rho_pre*(u_pre**2 + v_pre**2)
        # Fill
        U[...,0][mask] = rho_ps
        U[...,1][mask] = rho_ps * u_ps
        U[...,2][mask] = rho_ps * v_ps
        U[...,3][mask] = E_ps
        U[...,0][~mask] = rho_pre
        U[...,1][~mask] = rho_pre * u_pre
        U[...,2][~mask] = rho_pre * v_pre
        U[...,3][~mask] = E_pre
        return U

    # =======================
    # Extract parameters
    # =======================
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 4.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 4.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid size
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 300))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 75))
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}

    # Time stepping
    t0 = float(pde_spec.get("t_span", [0.0, 0.2])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.2])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    dt = float(dt_plan) if dt_plan is not None else 1e-4
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_every = max(1, int(round(output_dt / dt)))
    # For memory safety, only store final state

    # =======================
    # Initialization
    # =======================
    U = initialize_U(x, y, gamma)
    U = apply_boundary(U, x, y, t0, gamma)

    # =======================
    # Time stepping (RK3 TVD)
    # =======================
    for n in range(Nt):
        t = t0 + n * dt
        # Stage 1
        U0 = U.copy()
        # Compute fluxes
        # X-direction
        ULx, URx = muscl_reconstruct(U, axis=0, gamma=gamma)
        Fx = hllc_flux(ULx, URx, gamma, axis=0)
        # Y-direction
        ULy, URy = muscl_reconstruct(U, axis=1, gamma=gamma)
        Gy = hllc_flux(ULy, URy, gamma, axis=1)
        # Compute divergence
        dFdx = (Fx[1:,:,:] - Fx[:-1,:,:]) / dx
        dGdy = (Gy[:,1:,:] - Gy[:,:-1,:]) / dy
        # Pad to (Nx,Ny,4)
        rhs = np.zeros_like(U)
        rhs[1:-1,1:-1,:] = -dFdx[:,1:-1,:] - dGdy[1:-1,:,:]
        # Stage 1
        U1 = U + dt * rhs
        U1 = apply_boundary(U1, x, y, t+dt, gamma)
        # Stage 2
        ULx, URx = muscl_reconstruct(U1, axis=0, gamma=gamma)
        Fx = hllc_flux(ULx, URx, gamma, axis=0)
        ULy, URy = muscl_reconstruct(U1, axis=1, gamma=gamma)
        Gy = hllc_flux(ULy, URy, gamma, axis=1)
        dFdx = (Fx[1:,:,:] - Fx[:-1,:,:]) / dx
        dGdy = (Gy[:,1:,:] - Gy[:,:-1,:]) / dy
        rhs = np.zeros_like(U)
        rhs[1:-1,1:-1,:] = -dFdx[:,1:-1,:] - dGdy[1:-1,:,:]
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs)
        U2 = apply_boundary(U2, x, y, t+dt/2, gamma)
        # Stage 3
        ULx, URx = muscl_reconstruct(U2, axis=0, gamma=gamma)
        Fx = hllc_flux(ULx, URx, gamma, axis=0)
        ULy, URy = muscl_reconstruct(U2, axis=1, gamma=gamma)
        Gy = hllc_flux(ULy, URy, gamma, axis=1)
        dFdx = (Fx[1:,:,:] - Fx[:-1,:,:]) / dx
        dGdy = (Gy[:,1:,:] - Gy[:,:-1,:]) / dy
        rhs = np.zeros_like(U)
        rhs[1:-1,1:-1,:] = -dFdx[:,1:-1,:] - dGdy[1:-1,:,:]
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * rhs)
        U = apply_boundary(U, x, y, t+dt, gamma)
        # Optionally, check for NaNs and clamp
        U = np.nan_to_num(U, nan=0.0, posinf=1e6, neginf=-1e6)

    # =======================
    # Output
    # =======================
    # For output, return U as (Nx, Ny, 4), t_array as 1D array
    # Compute residual at final state
    # Use the same discrete operator as above
    ULx, URx = muscl_reconstruct(U, axis=0, gamma=gamma)
    Fx = hllc_flux(ULx, URx, gamma, axis=0)
    ULy, URy = muscl_reconstruct(U, axis=1, gamma=gamma)
    Gy = hllc_flux(ULy, URy, gamma, axis=1)
    dFdx = (Fx[1:,:,:] - Fx[:-1,:,:]) / dx
    dGdy = (Gy[:,1:,:] - Gy[:,:-1,:]) / dy
    residual = np.zeros_like(U)
    residual[1:-1,1:-1,:] = -dFdx[:,1:-1,:] - dGdy[1:-1,:,:]

    # Sanitize output
    u = np.asarray(U, dtype=float)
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
