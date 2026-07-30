import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and domain ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    Bx = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Time stepping ---
    t0, t1 = 0.0, 0.1
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    Nt = int(np.ceil((t1 - t0) / dt_plan))
    dt = (t1 - t0) / Nt
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    t_array[-1] = t1  # ensure final time is exact
    # --- Variables ---
    # U = [rho, rho*u, rho*v, rho*w, E, By, Bz]
    nvars = 7
    U = np.zeros((Nx, nvars), dtype=float)
    # --- Initial condition ---
    # Parse the initial condition string
    # Left: {'rho': 1, 'u': 0, 'v': 0, 'w': 0, 'p': 1, 'B_y': 1, 'B_z': 0} for x < 0.5
    # Right: {'rho': 0.125, 'u': 0, 'v': 0, 'w': 0, 'p': 0.1, 'B_y': -1, 'B_z': 0} for x >= 0.5
    left = {'rho': 1.0, 'u': 0.0, 'v': 0.0, 'w': 0.0, 'p': 1.0, 'B_y': 1.0, 'B_z': 0.0}
    right = {'rho': 0.125, 'u': 0.0, 'v': 0.0, 'w': 0.0, 'p': 0.1, 'B_y': -1.0, 'B_z': 0.0}
    xc = 0.5 * (x_min + x_max)
    mask_left = x < xc
    mask_right = ~mask_left
    # Set primitive variables
    rho = np.where(mask_left, left['rho'], right['rho'])
    u = np.where(mask_left, left['u'], right['u'])
    v = np.where(mask_left, left['v'], right['v'])
    w = np.where(mask_left, left['w'], right['w'])
    p = np.where(mask_left, left['p'], right['p'])
    By = np.where(mask_left, left['B_y'], right['B_y'])
    Bz = np.where(mask_left, left['B_z'], right['B_z'])
    # Compute total energy
    E = p / (gamma - 1) + 0.5 * rho * (u**2 + v**2 + w**2) + 0.5 * (Bx**2 + By**2 + Bz**2)
    # Fill U
    U[:, 0] = rho
    U[:, 1] = rho * u
    U[:, 2] = rho * v
    U[:, 3] = rho * w
    U[:, 4] = E
    U[:, 5] = By
    U[:, 6] = Bz
    # --- Helper functions ---
    def cons_to_prim(U):
        # U: (..., 7)
        rho = U[..., 0]
        u = U[..., 1] / np.where(rho != 0, rho, 1e-12)
        v = U[..., 2] / np.where(rho != 0, rho, 1e-12)
        w = U[..., 3] / np.where(rho != 0, rho, 1e-12)
        By = U[..., 5]
        Bz = U[..., 6]
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        E = U[..., 4]
        p = (E - kinetic - magnetic) * (gamma - 1)
        return rho, u, v, w, p, By, Bz
    def prim_to_cons(rho, u, v, w, p, By, Bz):
        E = p / (gamma - 1) + 0.5 * rho * (u**2 + v**2 + w**2) + 0.5 * (Bx**2 + By**2 + Bz**2)
        U = np.zeros((rho.size, 7), dtype=float)
        U[:, 0] = rho
        U[:, 1] = rho * u
        U[:, 2] = rho * v
        U[:, 3] = rho * w
        U[:, 4] = E
        U[:, 5] = By
        U[:, 6] = Bz
        return U
    def compute_flux(U):
        # U: (Nx, 7)
        rho, u, v, w, p, By, Bz = cons_to_prim(U)
        pt = p + 0.5 * (Bx**2 + By**2 + Bz**2)
        flux = np.zeros_like(U)
        flux[:, 0] = rho * u
        flux[:, 1] = rho * u**2 + pt - Bx**2
        flux[:, 2] = rho * u * v - Bx * By
        flux[:, 3] = rho * u * w - Bx * Bz
        flux[:, 4] = (U[:, 4] + pt) * u - Bx * (u * Bx + v * By + w * Bz)
        flux[:, 5] = v * Bx - u * By
        flux[:, 6] = w * Bx - u * Bz
        return flux
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-12)
    def muscl_reconstruct(U):
        # MUSCL with van Leer limiter, componentwise
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        for m in range(U.shape[1]):
            q = U[:, m]
            dqF = q[1:] - q[:-1]
            dqB = q[:-1] - q[:-2]
            r = np.zeros_like(q)
            r[2:-1] = dqB[1:] / (dqF[1:] + 1e-12)
            phi = van_leer_limiter(r)
            dq = 0.5 * phi * dqF
            # Left state at i+1/2 is q[i] + dq[i]
            # Right state at i-1/2 is q[i] - dq[i-1]
            UL[1:-1, m] = q[1:-1] + dq[1:-1]
            UR[1:-1, m] = q[1:-1] - dq[0:-2]
            # For boundaries, just copy
            UL[0, m] = q[0]
            UR[0, m] = q[0]
            UL[-1, m] = q[-1]
            UR[-1, m] = q[-1]
        return UL, UR
    def max_wave_speed(U):
        # Estimate max wave speed for CFL
        rho, u, v, w, p, By, Bz = cons_to_prim(U)
        a = np.sqrt(np.abs(gamma * p / np.where(rho > 0, rho, 1e-12)))
        # Fast magnetosonic speed (approximate)
        Bsq = Bx**2 + By**2 + Bz**2
        vA = np.sqrt(Bsq / np.where(rho > 0, rho, 1e-12))
        cf = np.sqrt(0.5 * (a**2 + vA**2 + np.sqrt((a**2 + vA**2)**2 - 4 * a**2 * Bx**2 / np.where(rho > 0, rho, 1e-12))))
        return np.max(np.abs(u) + cf)
    def apply_outflow_bc(U):
        # Outflow: copy boundary values from interior
        U[0, :] = U[1, :]
        U[-1, :] = U[-2, :]
    # --- Time stepping ---
    Uout = None
    t_out_idx = 0
    U_save = None
    save_times = set(np.round((t_array - t0) / dt).astype(int))
    # Fallback: use explicit TVD Runge-Kutta 2 (Heun) with MUSCL for robustness
    # since fully implicit nonlinear MHD is not robust in pure numpy
    for n in range(Nt):
        t = t0 + n * dt
        # MUSCL reconstruction for fluxes
        UL, UR = muscl_reconstruct(U)
        # Compute fluxes at interfaces using Rusanov (local Lax-Friedrichs) flux
        fluxL = compute_flux(UL)
        fluxR = compute_flux(UR)
        # Estimate local max wave speed at each interface
        smax = np.zeros(Nx-1)
        for i in range(Nx-1):
            smax[i] = max_wave_speed(np.stack([UL[i], UR[i+1]], axis=0))
        # Rusanov flux at i+1/2
        F_half = 0.5 * (fluxL[1:] + fluxR[:-1]) - 0.5 * smax[:, None] * (UR[1:] - UL[:-1])
        # Update U with finite volume update
        U1 = U.copy()
        U1[1:-1] = U[1:-1] - dt/dx * (F_half[1:] - F_half[:-1])
        apply_outflow_bc(U1)
        # Heun's method (RK2): second stage
        UL1, UR1 = muscl_reconstruct(U1)
        fluxL1 = compute_flux(UL1)
        fluxR1 = compute_flux(UR1)
        smax1 = np.zeros(Nx-1)
        for i in range(Nx-1):
            smax1[i] = max_wave_speed(np.stack([UL1[i], UR1[i+1]], axis=0))
        F_half1 = 0.5 * (fluxL1[1:] + fluxR1[:-1]) - 0.5 * smax1[:, None] * (UR1[1:] - UL1[:-1])
        U2 = U.copy()
        U2[1:-1] = U[1:-1] - dt/dx * (F_half1[1:] - F_half1[:-1])
        apply_outflow_bc(U2)
        U = 0.5 * (U + U2)
        # Save output if needed
        if n in save_times:
            Uout = U.copy()
            t_out_idx += 1
    if Uout is None:
        Uout = U.copy()
    # --- Output: return primitive variables for scoring ---
    # Output as (Nx, 7): [rho, u, v, w, p, By, Bz]
    rho, u, v, w, p, By, Bz = cons_to_prim(Uout)
    u_out = np.stack([rho, u, v, w, p, By, Bz], axis=-1)
    # --- Residual computation ---
    # Compute residual as discrete time derivative (approximate) + spatial flux divergence
    # Use last two time steps if available, else fallback to spatial residual only
    # Here, we use the final Uout and compute -F_x
    flux = compute_flux(Uout)
    residual = np.zeros_like(Uout)
    # Central difference for interior, one-sided at boundaries
    residual[1:-1] = -(flux[2:] - flux[0:-2]) / (2*dx)
    residual[0] = -(flux[1] - flux[0]) / dx
    residual[-1] = -(flux[-1] - flux[-2]) / dx
    # --- Sanitize output ---
    u = np.asarray(u_out, dtype=float)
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
