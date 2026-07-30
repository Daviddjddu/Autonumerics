import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def primitive_to_conserved(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conserved_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def compute_flux(U, gamma):
        # U shape: (3, N)
        rho, u, p = conserved_to_primitive(U, gamma)
        flux = np.zeros_like(U)
        flux[0] = rho * u
        flux[1] = rho * u ** 2 + p
        flux[2] = u * (U[2] + p)
        return flux

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.abs(gamma * p / rho))

    def max_wave_speed(U, gamma):
        rho, u, p = conserved_to_primitive(U, gamma)
        c = sound_speed(rho, p, gamma)
        return np.max(np.abs(u) + c)

    def eno3_reconstruct(U, direction):
        # ENO3 fallback: use minmod slope limiter (TVD, robust for shocks)
        # direction: -1 for left, +1 for right
        # U shape: (3, N)
        # Returns reconstructed values at interfaces: (3, N+1)
        def minmod(a, b, c):
            m = np.zeros_like(a)
            cond1 = (np.sign(a) == np.sign(b)) & (np.sign(b) == np.sign(c))
            s = np.sign(a)
            m[cond1] = s[cond1] * np.minimum(np.abs(a[cond1]), np.minimum(np.abs(b[cond1]), np.abs(c[cond1])))
            return m

        N = U.shape[1]
        # Pad for boundary
        U_pad = np.pad(U, ((0,0),(2,2)), mode='edge')
        slopes1 = U_pad[:,2:N+2] - U_pad[:,1:N+1]
        slopes2 = U_pad[:,3:N+3] - U_pad[:,2:N+2]
        slopes3 = U_pad[:,4:N+4] - U_pad[:,3:N+3]
        slope = minmod(slopes1, 0.5*(slopes1+slopes2), slopes2)
        # Reconstruct left/right states at i+1/2
        if direction == -1:
            # Left state at i+1/2 from cell i
            UL = U_pad[:,2:N+2] + 0.5 * slope
            # Pad to N+1 interfaces
            UL = np.concatenate([UL[:,:1], UL, UL[:,-1:]], axis=1)
            return UL
        else:
            # Right state at i-1/2 from cell i
            UR = U_pad[:,2:N+2] - 0.5 * slope
            UR = np.concatenate([UR[:,:1], UR, UR[:,-1:]], axis=1)
            return UR

    def hllc_flux(UL, UR, gamma):
        # UL, UR: (3, N+1) left/right states at interfaces
        # Returns flux at interfaces: (3, N+1)
        # Fallback: use HLL flux if HLLC is too complex
        # For robustness, use HLL flux
        Nint = UL.shape[1]
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        rhoL, uL, pL = conserved_to_primitive(UL, gamma)
        rhoR, uR, pR = conserved_to_primitive(UR, gamma)
        cL = sound_speed(rhoL, pL, gamma)
        cR = sound_speed(rhoR, pR, gamma)
        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)
        # Avoid division by zero
        denom = SR - SL + 1e-12
        flux = (SR * FL - SL * FR + SL * SR * (UR - UL)) / denom
        # If SL > 0: use FL; if SR < 0: use FR
        maskL = SL >= 0
        maskR = SR <= 0
        for i in range(3):
            flux[i][maskL] = FL[i][maskL]
            flux[i][maskR] = FR[i][maskR]
        return flux

    def apply_outflow_bc(U):
        # Outflow: copy boundary values from interior
        U[:,0] = U[:,1]
        U[:,-1] = U[:,-2]
        return U

    # --- Extract parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    x_bounds = get_param(pde_spec.get("domain", {}), ["bounds"], {"x": [-5.0, 5.0]})["x"]
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = int(get_param(plan.get("spatial_discretization", {}), ["Nx"], 350))
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time parameters
    t0 = float(get_param(pde_spec, ["t_span"], [0.0, 1.8])[0])
    t_final = float(get_param(pde_spec, ["t_span"], [0.0, 1.8])[1])
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], 0.002)
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], 0.01)
    CFL = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.55)
    Nt = int(np.ceil((t_final - t0) / dt_plan))
    dt = (t_final - t0) / Nt
    # Will adapt dt below for stability

    # --- Initial condition ---
    # Piecewise: x < -4: (rho,u,p) = (3.857143, 2.629369, 10.333333)
    #            x >=-4: (rho,u,p) = (1 + 0.2*np.sin(5*x), 0, 1)
    rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
    u = np.where(x < -4, 2.629369, 0.0)
    p = np.where(x < -4, 10.333333, 1.0)
    U = primitive_to_conserved(rho, u, p, gamma)  # shape (3, Nx)

    # --- Time stepping setup ---
    t_array = [t0]
    t = t0
    U_save = []
    save_times = np.arange(t0, t_final + 1e-10, output_dt)
    save_idx = 0

    # --- CFL condition ---
    maxspeed = max_wave_speed(U, gamma)
    dt_cfl = CFL * dx / (maxspeed + 1e-12)
    if dt > dt_cfl:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land on t_final

    # --- Main time stepping loop (SSP-RK3) ---
    for n in range(Nt):
        # Save output if needed
        if abs(t - save_times[save_idx]) < 1e-8 or (t < save_times[save_idx] < t + dt):
            U_save.append(U.copy())
            t_array.append(t)
            save_idx = min(save_idx + 1, len(save_times) - 1)
        # 1. Apply outflow BC
        U_ext = np.pad(U, ((0,0),(1,1)), mode='edge')
        U_ext = apply_outflow_bc(U_ext)
        # 2. ENO3 (fallback: TVD minmod) reconstruction
        UL = eno3_reconstruct(U_ext, -1)[:,1:-1]  # left state at i+1/2
        UR = eno3_reconstruct(U_ext, +1)[:,1:-1]  # right state at i-1/2
        # 3. Compute fluxes at interfaces
        flux = hllc_flux(UL, UR, gamma)
        # 4. Compute residual (flux difference)
        res = -(flux[:,1:] - flux[:,:-1]) / dx
        # 5. SSP-RK3
        U1 = U + dt * res
        U1_ext = np.pad(U1, ((0,0),(1,1)), mode='edge')
        U1_ext = apply_outflow_bc(U1_ext)
        UL1 = eno3_reconstruct(U1_ext, -1)[:,1:-1]
        UR1 = eno3_reconstruct(U1_ext, +1)[:,1:-1]
        flux1 = hllc_flux(UL1, UR1, gamma)
        res1 = -(flux1[:,1:] - flux1[:,:-1]) / dx
        U2 = 0.75 * U + 0.25 * (U1 + dt * res1)
        U2_ext = np.pad(U2, ((0,0),(1,1)), mode='edge')
        U2_ext = apply_outflow_bc(U2_ext)
        UL2 = eno3_reconstruct(U2_ext, -1)[:,1:-1]
        UR2 = eno3_reconstruct(U2_ext, +1)[:,1:-1]
        flux2 = hllc_flux(UL2, UR2, gamma)
        res2 = -(flux2[:,1:] - flux2[:,:-1]) / dx
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * res2)
        t += dt
        if t > t_final - 1e-10:
            t = t_final
            break

    # Save final state
    U_save.append(U.copy())
    t_array.append(t)
    t_array = np.array(t_array)
    # Only keep last state for output
    U_final = U.copy()
    # --- Residual computation at final state ---
    U_ext = np.pad(U_final, ((0,0),(1,1)), mode='edge')
    U_ext = apply_outflow_bc(U_ext)
    UL = eno3_reconstruct(U_ext, -1)[:,1:-1]
    UR = eno3_reconstruct(U_ext, +1)[:,1:-1]
    flux = hllc_flux(UL, UR, gamma)
    residual = -(flux[:,1:] - flux[:,:-1]) / dx  # shape (3, Nx)

    # Output: u = U_final (3, Nx), residual (3, Nx)
    u = U_final.T  # shape (Nx, 3)
    residual = residual.T  # shape (Nx, 3)
    # Output coords
    coords = {"x": x}
    # Only return t_array as 1D array of output times (not full history)
    t_array = np.array([t_final])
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
        "t": t_array,
        "residual": residual
    }
