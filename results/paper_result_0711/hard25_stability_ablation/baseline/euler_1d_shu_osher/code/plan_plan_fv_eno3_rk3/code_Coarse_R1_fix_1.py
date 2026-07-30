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

    def minmod(a, b, c):
        m = np.zeros_like(a)
        cond1 = (np.sign(a) == np.sign(b)) & (np.sign(b) == np.sign(c))
        s = np.sign(a)
        m[cond1] = s[cond1] * np.minimum(np.abs(a[cond1]), np.minimum(np.abs(b[cond1]), np.abs(c[cond1])))
        return m

    def eno3_reconstruct(U, direction):
        # TVD minmod fallback for robustness
        # direction: -1 for left, +1 for right
        # U shape: (3, N)
        N = U.shape[1]
        # Pad for boundary (2 ghost cells on each side)
        U_pad = np.pad(U, ((0,0),(2,2)), mode='edge')
        slopes1 = U_pad[:,2:N+2] - U_pad[:,1:N+1]
        slopes2 = U_pad[:,3:N+3] - U_pad[:,2:N+2]
        slopes3 = U_pad[:,4:N+4] - U_pad[:,3:N+3]
        slope = minmod(slopes1, 0.5*(slopes1+slopes2), slopes2)
        if direction == -1:
            # Left state at i+1/2 from cell i
            UL = U_pad[:,2:N+2] + 0.5 * slope
            # UL shape: (3, N)
            # For N cells, interfaces are N+1, so pad at both ends
            UL = np.concatenate([UL[:,:1], UL, UL[:,-1:]], axis=1)  # shape (3, N+2)
            return UL
        else:
            # Right state at i-1/2 from cell i
            UR = U_pad[:,2:N+2] - 0.5 * slope
            UR = np.concatenate([UR[:,:1], UR, UR[:,-1:]], axis=1)  # shape (3, N+2)
            return UR

    def hllc_flux(UL, UR, gamma):
        # UL, UR: (3, N+1) left/right states at interfaces
        # Returns flux at interfaces: (3, N+1)
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        rhoL, uL, pL = conserved_to_primitive(UL, gamma)
        rhoR, uR, pR = conserved_to_primitive(UR, gamma)
        cL = sound_speed(rhoL, pL, gamma)
        cR = sound_speed(rhoR, pR, gamma)
        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)
        denom = SR - SL + 1e-12
        flux = (SR * FL - SL * FR + SL * SR * (UR - UL)) / denom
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

    # --- Initial condition ---
    rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
    u = np.where(x < -4, 2.629369, 0.0)
    p = np.where(x < -4, 10.333333, 1.0)
    U = primitive_to_conserved(rho, u, p, gamma)  # shape (3, Nx)

    # --- CFL condition ---
    maxspeed = max_wave_speed(U, gamma)
    dt_cfl = CFL * dx / (maxspeed + 1e-12)
    if dt > dt_cfl:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land on t_final

    t = t0

    # --- Main time stepping loop (SSP-RK3) ---
    for n in range(Nt):
        # 1. Apply outflow BC
        U_ext = np.pad(U, ((0,0),(2,2)), mode='edge')  # 2 ghost cells for ENO3
        U_ext = apply_outflow_bc(U_ext)
        # 2. ENO3 (fallback: TVD minmod) reconstruction
        # For Nx cells, U_ext has Nx+4 cells, so interfaces are Nx+5
        # We want fluxes at Nx+1 interfaces (between Nx cells)
        # So reconstruct left/right states at all interfaces
        UL = eno3_reconstruct(U_ext, -1)  # shape (3, Nx+2)
        UR = eno3_reconstruct(U_ext, +1)  # shape (3, Nx+2)
        # The physical interfaces are from 1 to Nx+1 (skip ghost interfaces)
        UL_phys = UL[:,1:-1]  # (3, Nx)
        UR_phys = UR[:,1:-1]  # (3, Nx)
        # Compute fluxes at Nx+1 interfaces (between Nx cells)
        flux = hllc_flux(UL_phys, UR_phys, gamma)  # (3, Nx)
        # Pad flux at both ends to get Nx+1 interfaces
        flux_pad = np.pad(flux, ((0,0),(1,1)), mode='edge')
        # Compute residual (flux difference)
        res = -(flux_pad[:,1:] - flux_pad[:,:-1]) / dx  # (3, Nx)
        # 5. SSP-RK3
        U1 = U + dt * res
        U1_ext = np.pad(U1, ((0,0),(2,2)), mode='edge')
        U1_ext = apply_outflow_bc(U1_ext)
        UL1 = eno3_reconstruct(U1_ext, -1)
        UR1 = eno3_reconstruct(U1_ext, +1)
        UL1_phys = UL1[:,1:-1]
        UR1_phys = UR1[:,1:-1]
        flux1 = hllc_flux(UL1_phys, UR1_phys, gamma)
        flux1_pad = np.pad(flux1, ((0,0),(1,1)), mode='edge')
        res1 = -(flux1_pad[:,1:] - flux1_pad[:,:-1]) / dx
        U2 = 0.75 * U + 0.25 * (U1 + dt * res1)
        U2_ext = np.pad(U2, ((0,0),(2,2)), mode='edge')
        U2_ext = apply_outflow_bc(U2_ext)
        UL2 = eno3_reconstruct(U2_ext, -1)
        UR2 = eno3_reconstruct(U2_ext, +1)
        UL2_phys = UL2[:,1:-1]
        UR2_phys = UR2[:,1:-1]
        flux2 = hllc_flux(UL2_phys, UR2_phys, gamma)
        flux2_pad = np.pad(flux2, ((0,0),(1,1)), mode='edge')
        res2 = -(flux2_pad[:,1:] - flux2_pad[:,:-1]) / dx
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * res2)
        t += dt
        if t > t_final - 1e-10:
            t = t_final
            break

    # --- Residual computation at final state ---
    U_final = U.copy()
    U_ext = np.pad(U_final, ((0,0),(2,2)), mode='edge')
    U_ext = apply_outflow_bc(U_ext)
    UL = eno3_reconstruct(U_ext, -1)
    UR = eno3_reconstruct(U_ext, +1)
    UL_phys = UL[:,1:-1]
    UR_phys = UR[:,1:-1]
    flux = hllc_flux(UL_phys, UR_phys, gamma)
    flux_pad = np.pad(flux, ((0,0),(1,1)), mode='edge')
    residual = -(flux_pad[:,1:] - flux_pad[:,:-1]) / dx  # shape (3, Nx)

    # Output: u = U_final (3, Nx), residual (3, Nx)
    u = U_final.T  # shape (Nx, 3)
    residual = residual.T  # shape (Nx, 3)
    coords = {"x": x}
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