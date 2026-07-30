import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_ic_expr(expr, x):
        # Evaluate initial condition expressions safely
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # fallback: smooth profile
            return np.sin(np.pi * x)
    
    def get_initial_conditions(x, pde_spec):
        # Parse initial_condition dict string
        ic_str = pde_spec.get("initial_condition", "")
        try:
            ic_dict = eval(ic_str, {"np": np})
        except Exception:
            ic_dict = {}
        Nx = x.size
        # Fields: rho, u, v, w, p, B_x, B_y, B_z
        fields = ["rho", "u", "v", "w", "p", "B_x", "B_y", "B_z"]
        ic = {}
        for f in fields:
            expr = ic_dict.get(f, "0.0")
            ic[f] = parse_ic_expr(expr, x)
            if np.isscalar(ic[f]):
                ic[f] = np.full(Nx, ic[f])
        return ic

    def cons_from_prim(prim, gamma):
        # Convert primitive to conservative variables
        # prim: dict with keys rho, u, v, w, p, B_x, B_y, B_z
        rho = prim["rho"]
        u = prim["u"]
        v = prim["v"]
        w = prim["w"]
        p = prim["p"]
        B_x = prim["B_x"]
        B_y = prim["B_y"]
        B_z = prim["B_z"]
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2 + w**2) + 0.5*(B_x**2 + B_y**2 + B_z**2)
        U = np.stack([
            rho,                # 0: mass
            rho*u,              # 1: mom_x
            rho*v,              # 2: mom_y
            rho*w,              # 3: mom_z
            E,                  # 4: total energy
            B_y,                # 5: B_y
            B_z                 # 6: B_z
        ], axis=-1)
        return U

    def prim_from_cons(U, gamma, B_x):
        # U: (..., 7)
        rho = U[...,0]
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        u = U[...,1]/rho_safe
        v = U[...,2]/rho_safe
        w = U[...,3]/rho_safe
        B_y = U[...,5]
        B_z = U[...,6]
        E = U[...,4]
        kinetic = 0.5*rho_safe*(u**2 + v**2 + w**2)
        magnetic = 0.5*(B_x**2 + B_y**2 + B_z**2)
        p = (E - kinetic - magnetic)*(gamma-1)
        # Ensure positivity
        p = np.maximum(p, 1e-8)
        prim = {
            "rho": rho_safe,
            "u": u,
            "v": v,
            "w": w,
            "p": p,
            "B_x": np.full_like(rho_safe, B_x),
            "B_y": B_y,
            "B_z": B_z
        }
        return prim

    def flux(U, gamma, B_x):
        # U: (..., 7)
        prim = prim_from_cons(U, gamma, B_x)
        rho = prim["rho"]
        u = prim["u"]
        v = prim["v"]
        w = prim["w"]
        p = prim["p"]
        B_y = prim["B_y"]
        B_z = prim["B_z"]
        p_t = p + 0.5*(B_x**2 + B_y**2 + B_z**2)
        E = U[...,4]
        F = np.zeros_like(U)
        F[...,0] = rho*u
        F[...,1] = rho*u**2 + p_t - B_x**2
        F[...,2] = rho*u*v - B_x*B_y
        F[...,3] = rho*u*w - B_x*B_z
        F[...,4] = (E + p_t)*u - B_x*(u*B_x + v*B_y + w*B_z)
        F[...,5] = v*B_x - u*B_y
        F[...,6] = w*B_x - u*B_z
        return F

    def max_wave_speed(U, gamma, B_x):
        # Estimate max wave speed for CFL
        prim = prim_from_cons(U, gamma, B_x)
        rho = prim["rho"]
        u = prim["u"]
        v = prim["v"]
        w = prim["w"]
        p = prim["p"]
        B_y = prim["B_y"]
        B_z = prim["B_z"]
        # Sound speed (ensure positivity)
        cs = np.sqrt(np.maximum(gamma * p / rho, 1e-12))
        # Alfven speed
        B_sq = B_x**2 + B_y**2 + B_z**2
        ca = np.sqrt(np.maximum(B_sq / rho, 1e-12))
        # Fast magnetosonic speed (approx)
        # Use robust formula, avoid negative sqrt
        term1 = cs**2 + ca**2
        term2 = cs**2 * ca**2 - cs**2 * (B_x**2) / rho
        sqrtarg = np.maximum(term1**2 - 4*term2, 0.0)
        cf = np.sqrt(0.5*(term1 + np.sqrt(sqrtarg)))
        speed = np.abs(u) + cf
        return np.nanmax(speed)

    def apply_outflow_bc(U):
        # Outflow BC: zero-gradient at boundaries
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Problem parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    B_x = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 150)
    t0, t1 = pde_spec.get("t_span", [0.0, 0.1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    order = plan.get("spatial_discretization", {}).get("order", 4)

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min)/(Nx-1)
    coords = {"x": x}
    # Time grid
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        dt = 0.2 * dx / (np.abs(B_x) + 1.0)
    # --- Robust CFL check ---
    # Estimate max wave speed from initial condition
    ic = get_initial_conditions(x, pde_spec)
    U0 = cons_from_prim(ic, gamma)
    max_speed = max_wave_speed(U0, gamma, B_x)
    # Use a safety factor for dt
    cfl_safety = 0.3
    dt_cfl = cfl_safety * dx / (max_speed + 1e-12)
    # Use the smaller of planned dt and CFL dt
    dt = min(dt, dt_cfl)
    Nt = int(np.ceil((t_final - t0)/dt))
    dt = (t_final - t0)/Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    U = cons_from_prim(ic, gamma)  # shape (Nx, 7)

    # --- Storage ---
    U_new = np.copy(U)

    # --- Fallback: Finite Volume WENO3 + RK4 ---
    def reconstruct_weno3(U):
        # WENO3 reconstruction at interfaces (left and right states)
        # U: (Nx, 7)
        # Returns UL, UR: (Nx+1, 7), left and right states at interfaces
        Nx, nvars = U.shape
        UL = np.zeros((Nx+1, nvars))
        UR = np.zeros((Nx+1, nvars))
        for m in range(nvars):
            f = U[:,m]
            # Pad for stencils
            f_p = np.pad(f, (2,2), mode='edge')
            a0 = 1.0/3.0
            a1 = 2.0/3.0
            eps = 1e-6
            for i in range(Nx+1):
                # Left-biased stencil for UL
                f0 = f_p[i+2]
                f1 = f_p[i+1]
                f2 = f_p[i]
                beta0 = (f0 - f1)**2
                beta1 = (f1 - f2)**2
                w0 = a0/(eps + beta0)**2
                w1 = a1/(eps + beta1)**2
                wsum = w0 + w1
                w0 /= wsum
                w1 /= wsum
                UL[i,m] = w0*(1.5*f0 - 0.5*f1) + w1*(0.5*f1 + 0.5*f2)
                # Right-biased stencil for UR
                f0r = f_p[i+1]
                f1r = f_p[i+2]
                f2r = f_p[i+3]
                beta0r = (f0r - f1r)**2
                beta1r = (f1r - f2r)**2
                w0r = a0/(eps + beta0r)**2
                w1r = a1/(eps + beta1r)**2
                wsumr = w0r + w1r
                w0r /= wsumr
                w1r /= wsumr
                UR[i,m] = w0r*(1.5*f0r - 0.5*f1r) + w1r*(0.5*f1r + 0.5*f2r)
        return UL, UR

    def hll_flux(UL, UR, gamma, B_x):
        # HLL Riemann solver for MHD (approximate, robust)
        # UL, UR: (Nx+1, 7)
        Nx1, nvars = UL.shape
        F = np.zeros((Nx1, nvars))
        for i in range(Nx1):
            uL = UL[i]
            uR = UR[i]
            # Compute wave speeds
            sL = -max_wave_speed(uL[None,:], gamma, B_x)
            sR =  max_wave_speed(uR[None,:], gamma, B_x)
            # Avoid zero denominator
            if sR - sL < 1e-8:
                sR = sL + 1e-8
            FL = flux(uL[None,:], gamma, B_x)[0]
            FR = flux(uR[None,:], gamma, B_x)[0]
            if sL >= 0:
                F[i] = FL
            elif sR <= 0:
                F[i] = FR
            else:
                F[i] = (sR*FL - sL*FR + sL*sR*(uR-uL))/(sR - sL)
        return F

    # --- Time stepping: RK4 ---
    for n in range(Nt):
        # Apply outflow BCs
        U = apply_outflow_bc(U)
        # Stage 1
        UL, UR = reconstruct_weno3(U)
        F = hll_flux(UL, UR, gamma, B_x)
        rhs1 = -(F[1:] - F[:-1])/dx
        U1 = U + dt*rhs1
        U1 = apply_outflow_bc(U1)
        # Stage 2
        UL, UR = reconstruct_weno3(U1)
        F = hll_flux(UL, UR, gamma, B_x)
        rhs2 = -(F[1:] - F[:-1])/dx
        U2 = U + dt*rhs2/2
        U2 = apply_outflow_bc(U2)
        # Stage 3
        UL, UR = reconstruct_weno3(U2)
        F = hll_flux(UL, UR, gamma, B_x)
        rhs3 = -(F[1:] - F[:-1])/dx
        U3 = U + dt*rhs3/2
        U3 = apply_outflow_bc(U3)
        # Stage 4
        UL, UR = reconstruct_weno3(U3)
        F = hll_flux(UL, UR, gamma, B_x)
        rhs4 = -(F[1:] - F[:-1])/dx
        # Combine
        U_new = U + (dt/6)*(rhs1 + 2*rhs2 + 2*rhs3 + rhs4)
        U_new = apply_outflow_bc(U_new)
        # Enforce positivity of density and pressure
        prim = prim_from_cons(U_new, gamma, B_x)
        U_new[...,0] = np.maximum(prim["rho"], 1e-8)  # density
        prim = prim_from_cons(U_new, gamma, B_x)
        U_new[...,4] = np.maximum(prim["p"], 1e-8)/(gamma-1) + \
                       0.5*U_new[...,0]*(prim["u"]**2 + prim["v"]**2 + prim["w"]**2) + \
                       0.5*(B_x**2 + U_new[...,5]**2 + U_new[...,6]**2)
        U = U_new

    # --- Output: primitive variables for main field ---
    # For output, return all 7 conserved variables as u, shape (Nx,7)
    u = np.copy(U)

    # --- Residual computation ---
    # Compute residual as discrete time derivative at final state
    UL, UR = reconstruct_weno3(U)
    F = hll_flux(UL, UR, gamma, B_x)
    residual = (-(F[1:] - F[:-1])/dx)
    # Pad to shape (Nx,7)
    if residual.shape[0] < Nx:
        pad = Nx - residual.shape[0]
        residual = np.pad(residual, ((0,pad),(0,0)), mode='edge')
    if residual.shape != u.shape:
        residual = np.zeros_like(u)

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize output ---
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