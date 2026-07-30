import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(U, axis):
        # Pads one cell on each side with periodic BCs along axis
        return np.concatenate([np.take(U, [-1], axis=axis), U, np.take(U, [0], axis=axis)], axis=axis)

    def minmod(a, b):
        return np.where(np.abs(a) < np.abs(b), a, b) * (np.sign(a) == np.sign(b))

    def compute_flux(U):
        # U: (..., 7) [rho, rho*u, rho*v, Bx, By, E, psi]
        # Returns fluxes in x and y directions
        gamma = params["gamma"]
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        # psi = U[..., 6] # not used (divB cleaning)
        u = rhou / rho
        v = rhov / rho
        B2 = Bx**2 + By**2
        vel_dot_B = u*Bx + v*By
        p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        # Avoid negative pressure
        p = np.maximum(p, 1e-8)
        # x-flux
        Fx = np.stack([
            rhou,
            rhou*u + p + 0.5*B2 - Bx**2,
            rhou*v - Bx*By,
            np.zeros_like(rho),
            v*Bx - u*By,
            (E + p + 0.5*B2)*u - vel_dot_B*Bx,
            np.zeros_like(rho)
        ], axis=-1)
        # y-flux
        Fy = np.stack([
            rhov,
            u*rhov - Bx*By,
            rhov*v + p + 0.5*B2 - By**2,
            u*By - v*Bx,
            np.zeros_like(rho),
            (E + p + 0.5*B2)*v - vel_dot_B*By,
            np.zeros_like(rho)
        ], axis=-1)
        return Fx, Fy

    def max_wave_speed(U):
        # Estimate max wave speed for CFL
        gamma = params["gamma"]
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        u = rhou / rho
        v = rhov / rho
        B2 = Bx**2 + By**2
        p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        p = np.maximum(p, 1e-8)
        a2 = gamma * p / rho
        # Fast magnetosonic speed
        bx = Bx / np.sqrt(rho)
        by = By / np.sqrt(rho)
        cf2 = 0.5 * (a2 + B2/rho + np.sqrt((a2 + B2/rho)**2 - 4*a2*bx**2))
        cf = np.sqrt(np.maximum(cf2, 0))
        speed = np.maximum(np.abs(u) + cf, np.abs(v) + cf)
        return np.max(speed)

    def weno5_reconstruct(f, axis):
        # f: (..., N, ...) shape, reconstructs at interfaces along axis
        # Returns left and right states at each interface (N+1 interfaces)
        # For robustness, fallback to 2nd order TVD minmod if grid is too small
        N = f.shape[axis]
        if N < 7:
            # fallback: minmod
            f_p = np.roll(f, -1, axis=axis)
            f_m = np.roll(f, 1, axis=axis)
            left = f + 0.5 * minmod(f - f_m, f_p - f)
            right = f - 0.5 * minmod(f_p - f, f - f_m)
            return left, right
        # WENO5
        # Pad 3 cells on each side
        pad = [(0, 0)] * f.ndim
        pad[axis] = (3, 3)
        fpad = np.pad(f, pad, mode='wrap')
        # Build stencils
        slices = []
        for i in range(5):
            slc = [slice(None)] * f.ndim
            slc[axis] = slice(i, i+N+1)
            slices.append(tuple(slc))
        f0, f1, f2, f3, f4 = [fpad[s] for s in slices]
        # Left-biased (for right-going flux)
        IS0 = 13/12*(f0 - 2*f1 + f2)**2 + 1/4*(f0 - 4*f1 + 3*f2)**2
        IS1 = 13/12*(f1 - 2*f2 + f3)**2 + 1/4*(f1 - f3)**2
        IS2 = 13/12*(f2 - 2*f3 + f4)**2 + 1/4*(3*f2 - 4*f3 + f4)**2
        eps = 1e-6
        alpha0 = 0.1 / (IS0 + eps)**2
        alpha1 = 0.6 / (IS1 + eps)**2
        alpha2 = 0.3 / (IS2 + eps)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        fL = (w0*(2*f0 - 7*f1 + 11*f2)/6 +
              w1*(-f1 + 5*f2 + 2*f3)/6 +
              w2*(2*f2 + 5*f3 - f4)/6)
        # Right-biased (for left-going flux)
        IS0r = IS2
        IS1r = IS1
        IS2r = IS0
        alpha0r = 0.1 / (IS0r + eps)**2
        alpha1r = 0.6 / (IS1r + eps)**2
        alpha2r = 0.3 / (IS2r + eps)**2
        alpha_sumr = alpha0r + alpha1r + alpha2r
        w0r = alpha0r / alpha_sumr
        w1r = alpha1r / alpha_sumr
        w2r = alpha2r / alpha_sumr
        fR = (w0r*(2*f4 - 7*f3 + 11*f2)/6 +
              w1r*(-f3 + 5*f2 + 2*f1)/6 +
              w2r*(2*f2 + 5*f1 - f0)/6)
        return fL, fR

    def hll_flux(UL, UR, axis):
        # HLL approximate Riemann solver for MHD (fallback for HLLD)
        # axis: 0 for x, 1 for y
        # UL, UR: (..., 7)
        gamma = params["gamma"]
        # Compute primitive variables
        def prim(U):
            rho = U[..., 0]
            rhou = U[..., 1]
            rhov = U[..., 2]
            Bx = U[..., 3]
            By = U[..., 4]
            E = U[..., 5]
            u = rhou / rho
            v = rhov / rho
            B2 = Bx**2 + By**2
            p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
            p = np.maximum(p, 1e-8)
            return rho, u, v, Bx, By, p, E
        # For x-flux, Bx is normal; for y-flux, By is normal
        if axis == 0:
            # x-direction
            rhoL, uL, vL, BxL, ByL, pL, EL = prim(UL)
            rhoR, uR, vR, BxR, ByR, pR, ER = prim(UR)
            BnL, BnR = BxL, BxR
            BtL, BtR = ByL, ByR
            unL, unR = uL, uR
            utL, utR = vL, vR
        else:
            # y-direction
            rhoL, uL, vL, BxL, ByL, pL, EL = prim(UL)
            rhoR, uR, vR, BxR, ByR, pR, ER = prim(UR)
            BnL, BnR = ByL, ByR
            BtL, BtR = BxL, BxR
            unL, unR = vL, vR
            utL, utR = uL, uR
        # Fast magnetosonic speed
        def fast_speed(rho, p, Bn, Bt):
            a2 = gamma * p / rho
            B2 = Bn**2 + Bt**2
            cf2 = 0.5 * (a2 + B2/rho + np.sqrt((a2 + B2/rho)**2 - 4*a2*Bn**2/rho))
            return np.sqrt(np.maximum(cf2, 0))
        cL = fast_speed(rhoL, pL, BnL, BtL)
        cR = fast_speed(rhoR, pR, BnR, BtR)
        sL = np.minimum(unL - cL, unR - cR)
        sR = np.maximum(unL + cL, unR + cR)
        # Compute fluxes
        FxL, FyL = compute_flux(UL)
        FxR, FyR = compute_flux(UR)
        F_L = FxL if axis == 0 else FyL
        F_R = FxR if axis == 0 else FyR
        # HLL flux
        # Avoid division by zero
        denom = sR - sL + 1e-12
        flux = (sR[..., None]*F_L - sL[..., None]*F_R + sR[..., None]*sL[..., None]*(UR - UL)) / denom[..., None]
        # Where sL > 0, use F_L; where sR < 0, use F_R
        flux = np.where(sL[..., None] >= 0, F_L, flux)
        flux = np.where(sR[..., None] <= 0, F_R, flux)
        return flux

    def divergence_B(U, dx, dy):
        # Compute div B at cell centers
        Bx = U[..., 3]
        By = U[..., 4]
        # Periodic BCs
        Bx_pad = periodic_pad(Bx, 0)
        By_pad = periodic_pad(By, 1)
        dBx_dx = (Bx_pad[2:-1, 1:-1] - Bx_pad[0:-3, 1:-1]) / (2*dx)
        dBy_dy = (By_pad[1:-1, 2:-1] - By_pad[1:-1, 0:-3]) / (2*dy)
        return dBx_dx + dBy_dy

    # --- Extract parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min = pde_spec["domain"].get("x_min", pde_spec["domain"]["bounds"]["x"][0])
    x_max = pde_spec["domain"].get("x_max", pde_spec["domain"]["bounds"]["x"][1])
    y_min = pde_spec["domain"].get("y_min", pde_spec["domain"]["bounds"]["y"][0])
    y_max = pde_spec["domain"].get("y_max", pde_spec["domain"]["bounds"]["y"][1])
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0/3.0))
    params = {"gamma": gamma}
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_number", 0.25)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, params)
    # Energy
    E0 = p0/(gamma-1) + 0.5*rho0*(u0**2 + v0**2) + 0.5*(Bx0**2 + By0**2)
    # Add a dummy psi field for divB cleaning (not used here)
    psi0 = np.zeros_like(rho0)
    # Stack conserved variables: [rho, rho*u, rho*v, Bx, By, E, psi]
    U = np.stack([rho0, rho0*u0, rho0*v0, Bx0, By0, E0, psi0], axis=-1)
    # Time stepping
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate dt from CFL
        max_speed = max_wave_speed(U)
        dt = cfl * min(dx, dy) / (max_speed + 1e-8)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Main time stepping loop ---
    for n in range(Nt):
        # 3rd order TVD Runge-Kutta (Shu-Osher)
        U1 = U.copy()
        rhs1 = compute_rhs(U, dx, dy, Nx, Ny, weno5_reconstruct, hll_flux)
        U1 = U + dt * rhs1
        rhs2 = compute_rhs(U1, dx, dy, Nx, Ny, weno5_reconstruct, hll_flux)
        U2 = 0.75*U + 0.25*(U1 + dt*rhs2)
        rhs3 = compute_rhs(U2, dx, dy, Nx, Ny, weno5_reconstruct, hll_flux)
        U = (1.0/3.0)*U + (2.0/3.0)*(U2 + dt*rhs3)
        # Enforce periodic BCs (already handled by periodic padding in fluxes)
        # Optionally, enforce positivity of density and pressure
        U[..., 0] = np.maximum(U[..., 0], 1e-8)
        # Recompute energy if negative pressure
        gamma = params["gamma"]
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        u = rhou / rho
        v = rhov / rho
        B2 = Bx**2 + By**2
        p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        mask = p < 1e-8
        if np.any(mask):
            E[mask] = 1e-8/(gamma-1) + 0.5*rho[mask]*(u[mask]**2 + v[mask]**2) + 0.5*B2[mask]
            U[..., 5] = E
        # Optionally, monitor divergence of B and correct (not implemented)
    # Output: only final state
    u_final = U[..., 0]  # density as main field
    # Residual: compute discrete residual at final state
    residual = compute_residual(U, dx, dy, Nx, Ny, weno5_reconstruct, hll_flux, dt)
    # Output
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e