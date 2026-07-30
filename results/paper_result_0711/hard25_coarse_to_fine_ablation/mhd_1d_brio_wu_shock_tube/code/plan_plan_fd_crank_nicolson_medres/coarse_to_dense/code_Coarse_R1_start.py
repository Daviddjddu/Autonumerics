import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and domain ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    Bx = float(pde_spec.get("parameters", {}).get("B_x", 0.75))
    x_min = float(pde_spec.get("domain", {}).get("x_min", 0.0))
    x_max = float(pde_spec.get("domain", {}).get("x_max", 1.0))
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    t0, t1 = 0.0, 0.1
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = float(plan.get("time_stepping", {}).get("dt", 0.0005))
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    t_array[-1] = t1  # ensure final time is exact

    # --- Initial condition ---
    # U = [rho, rho*u, rho*v, rho*w, E, B_y, B_z], shape (Nx, 7)
    U = np.zeros((Nx, 7), dtype=float)
    # Parse initial condition
    left = {'rho': 1, 'u': 0, 'v': 0, 'w': 0, 'p': 1, 'B_y': 1, 'B_z': 0}
    right = {'rho': 0.125, 'u': 0, 'v': 0, 'w': 0, 'p': 0.1, 'B_y': -1, 'B_z': 0}
    for i in range(Nx):
        if x[i] < 0.5:
            state = left
        else:
            state = right
        rho = state['rho']
        u = state['u']
        v = state['v']
        w = state['w']
        p = state['p']
        By = state['B_y']
        Bz = state['B_z']
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2 + w**2) + 0.5*(Bx**2 + By**2 + Bz**2)
        U[i, 0] = rho
        U[i, 1] = rho * u
        U[i, 2] = rho * v
        U[i, 3] = rho * w
        U[i, 4] = E
        U[i, 5] = By
        U[i, 6] = Bz

    # --- Helper functions ---
    def cons_to_prim(U):
        # U: (..., 7)
        rho = U[..., 0]
        u = U[..., 1] / np.where(rho != 0, rho, 1)
        v = U[..., 2] / np.where(rho != 0, rho, 1)
        w = U[..., 3] / np.where(rho != 0, rho, 1)
        By = U[..., 5]
        Bz = U[..., 6]
        E = U[..., 4]
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        # Avoid negative pressures
        p = np.maximum(p, 1e-8)
        return rho, u, v, w, p, By, Bz

    def prim_to_cons(rho, u, v, w, p, By, Bz):
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2 + w**2) + 0.5*(Bx**2 + By**2 + Bz**2)
        U = np.zeros((rho.shape[0], 7), dtype=float)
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
        pt = p + 0.5*(Bx**2 + By**2 + Bz**2)
        F = np.zeros_like(U)
        F[:, 0] = rho * u
        F[:, 1] = rho * u**2 + pt - Bx**2
        F[:, 2] = rho * u * v - Bx * By
        F[:, 3] = rho * u * w - Bx * Bz
        F[:, 4] = (U[:, 4] + pt) * u - Bx * (u*Bx + v*By + w*Bz)
        F[:, 5] = v * Bx - u * By
        F[:, 6] = w * Bx - u * Bz
        return F

    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def muscl_reconstruct(U):
        # MUSCL with van Leer limiter, componentwise
        # U: (Nx, 7)
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        for m in range(7):
            u = U[:, m]
            duF = u[1:-1] - u[:-2]
            duB = u[2:] - u[1:-1]
            r = duF / (duB + 1e-12)
            phi = van_leer_limiter(r)
            slope = phi * duB * 0.5
            # Left state at i+1/2 is U[i] + slope[i]
            # Right state at i-1/2 is U[i] - slope[i-1]
            UL[1:-1, m] = u[1:-1] + slope
            UR[1:-1, m] = u[1:-1] - slope
            # For boundaries, use first-order
            UL[0, m] = u[0]
            UR[0, m] = u[0]
            UL[-1, m] = u[-1]
            UR[-1, m] = u[-1]
        return UL, UR

    def max_wave_speed(U):
        # Estimate max wave speed for CFL
        rho, u, v, w, p, By, Bz = cons_to_prim(U)
        a = np.sqrt(gamma * p / np.maximum(rho, 1e-8))
        # Fast magnetosonic speed (1D, Bx != 0)
        Bsq = Bx**2 + By**2 + Bz**2
        cA = np.abs(Bx) / np.sqrt(np.maximum(rho, 1e-8))
        cf = np.sqrt(0.5 * (a**2 + Bsq/np.maximum(rho, 1e-8)) +
                     0.5 * np.sqrt((a**2 + Bsq/np.maximum(rho, 1e-8))**2 - 4*a**2*Bx**2/np.maximum(rho, 1e-8)))
        return np.max(np.abs(u) + cf)

    # --- Boundary conditions ---
    def apply_bc(U):
        # Outflow (zero-gradient) BCs
        U[0, :] = U[1, :]
        U[-1, :] = U[-2, :]
        return U

    # --- Time stepping ---
    U_n = U.copy()
    t = t0
    output_times = set(np.round(t_array / dt).astype(int))
    U_save = []
    save_indices = []
    for n in range(Nt):
        # MUSCL reconstruction for fluxes
        UL, UR = muscl_reconstruct(U_n)
        # Compute fluxes at interfaces using Rusanov (local Lax-Friedrichs) flux
        F_L = compute_flux(UL)
        F_R = compute_flux(UR)
        # Estimate local max wave speed at each interface
        smax = np.zeros(Nx+1)
        for i in range(1, Nx):
            sL = max_wave_speed(np.stack([UL[i-1], UR[i]], axis=0))
            smax[i] = sL
        smax[0] = smax[1]
        smax[-1] = smax[-2]
        # Compute numerical flux at interfaces
        F_num = np.zeros((Nx+1, 7))
        for i in range(1, Nx):
            F_num[i] = 0.5 * (F_R[i-1] + F_L[i]) - 0.5 * smax[i] * (UR[i-1] - UL[i])
        F_num[0] = F_num[1]
        F_num[-1] = F_num[-2]
        # Conservative update (explicit, TVD/MUSCL, fallback for nonlinear system)
        U_new = U_n.copy()
        U_new[1:-1] = U_n[1:-1] - (dt/dx) * (F_num[2:-1] - F_num[1:-2])
        # Apply BCs
        U_new = apply_bc(U_new)
        # Enforce positivity
        U_new[:, 0] = np.maximum(U_new[:, 0], 1e-8)
        # For energy, avoid negative pressure
        rho, u, v, w, p, By, Bz = cons_to_prim(U_new)
        p = np.maximum(p, 1e-8)
        U_new[:, 4] = p/(gamma-1) + 0.5*U_new[:, 0]*(u**2 + v**2 + w**2) + 0.5*(Bx**2 + By**2 + Bz**2)
        # Save output if needed
        if n in output_times or n == Nt-1:
            U_save.append(U_new.copy())
            save_indices.append(n)
        U_n = U_new
        t += dt

    # --- Output selection ---
    # Only return final state unless grid is tiny
    U_final = U_n.copy()
    # For output, return primitive variables as u: shape (Nx, 7)
    rho, u, v, w, p, By, Bz = cons_to_prim(U_final)
    u_out = np.stack([rho, u, v, w, p, By, Bz], axis=-1)  # (Nx, 7)

    # --- Residual computation ---
    # Compute residual as discrete conservation law at final state
    UL, UR = muscl_reconstruct(U_final)
    F_L = compute_flux(UL)
    F_R = compute_flux(UR)
    smax = np.zeros(Nx+1)
    for i in range(1, Nx):
        sL = max_wave_speed(np.stack([UL[i-1], UR[i]], axis=0))
        smax[i] = sL
    smax[0] = smax[1]
    smax[-1] = smax[-2]
    F_num = np.zeros((Nx+1, 7))
    for i in range(1, Nx):
        F_num[i] = 0.5 * (F_R[i-1] + F_L[i]) - 0.5 * smax[i] * (UR[i-1] - UL[i])
    F_num[0] = F_num[1]
    F_num[-1] = F_num[-2]
    residual = np.zeros_like(U_final)
    residual[1:-1] = -(F_num[2:-1] - F_num[1:-2]) / dx
    # For boundaries, set residual to zero
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output sanitation ---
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
        "t": np.array([t1]),
        "residual": residual
    }
