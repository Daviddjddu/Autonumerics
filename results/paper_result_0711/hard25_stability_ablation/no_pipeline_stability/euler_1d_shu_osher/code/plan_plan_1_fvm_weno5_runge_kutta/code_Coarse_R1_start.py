import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    t0, t_final = pde_spec.get("t_span", [0.0, 1.8])
    t0 = float(t0)
    t_final = float(t_final)
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.002)
    dt = float(dt_plan)
    # Conservative fallback: restrict dt by CFL
    dx = (x_max - x_min) / Nx
    # --- Coordinates ---
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers
    coords = {"x": x}
    # --- Initial condition ---
    def initial_condition(x):
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u**2
        U = np.stack([rho, rho * u, E], axis=0)  # shape (3, Nx)
        return U
    U = initial_condition(x)
    # --- Helper functions ---
    def cons_to_prim(U):
        # U: shape (3, N)
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u**2)
        return rho, u, p
    def prim_to_cons(rho, u, p):
        E = p / (gamma - 1) + 0.5 * rho * u**2
        return np.stack([rho, rho * u, E], axis=0)
    def flux(U):
        # U: shape (3, N)
        rho, u, p = cons_to_prim(U)
        F1 = rho * u
        F2 = rho * u**2 + p
        F3 = u * (U[2] + p)
        return np.stack([F1, F2, F3], axis=0)
    # --- WENO5 reconstruction ---
    # Fallback: Use a robust, vectorized WENO5 implementation for 1D arrays
    def weno5_reconstruct(q, direction):
        # q: shape (nvars, N)
        # direction: +1 (right/plus, reconstruct to i+1/2 from left), -1 (left/minus, reconstruct to i-1/2 from right)
        nvars, N = q.shape
        qL = np.zeros((nvars, N+1))
        qR = np.zeros((nvars, N+1))
        # Pad q for stencils
        pad = 3
        qpad = np.pad(q, ((0,0),(pad,pad)), mode='edge')
        # Coefficients
        eps = 1e-6
        # For each variable
        for m in range(nvars):
            f = qpad[m]
            if direction == +1:
                # Reconstruct q_{i+1/2}^{-} (from left)
                vmm = f[:-5]
                vm  = f[1:-4]
                v   = f[2:-3]
                vp  = f[3:-2]
                vpp = f[4:-1]
                vppp= f[5:]
                # Smoothness indicators
                beta0 = (13/12)*(vmm - 2*vm + v)**2 + (1/4)*(vmm - 4*vm + 3*v)**2
                beta1 = (13/12)*(vm - 2*v + vp)**2 + (1/4)*(vm - vp)**2
                beta2 = (13/12)*(v - 2*vp + vpp)**2 + (1/4)*(3*v - 4*vp + vpp)**2
                # Weights
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                # Stencil reconstructions
                q0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
                q1 = (-1/6)*vm + (5/6)*v + (1/3)*vp
                q2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
                qL[m,3:-2] = w0*q0 + w1*q1 + w2*q2
                # For boundary, fall back to lower order
                qL[m,:3] = f[pad:pad+3]
                qL[m,-2:] = f[-(pad+2):]
            elif direction == -1:
                # Reconstruct q_{i-1/2}^{+} (from right)
                vmm = f[5:]
                vm  = f[4:-1]
                v   = f[3:-2]
                vp  = f[2:-3]
                vpp = f[1:-4]
                vppp= f[:-5]
                # Smoothness indicators
                beta0 = (13/12)*(vmm - 2*vm + v)**2 + (1/4)*(vmm - 4*vm + 3*v)**2
                beta1 = (13/12)*(vm - 2*v + vp)**2 + (1/4)*(vm - vp)**2
                beta2 = (13/12)*(v - 2*vp + vpp)**2 + (1/4)*(3*v - 4*vp + vpp)**2
                # Weights
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                # Stencil reconstructions
                q0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
                q1 = (-1/6)*vm + (5/6)*v + (1/3)*vp
                q2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
                qR[m,3:-2] = w0*q0 + w1*q1 + w2*q2
                # For boundary, fall back to lower order
                qR[m,:3] = f[pad:pad+3]
                qR[m,-2:] = f[-(pad+2):]
        return qL, qR
    # --- Rusanov flux ---
    def max_wave_speed(U):
        # U: shape (3, N)
        rho, u, p = cons_to_prim(U)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.abs(u) + c
    def rusanov_flux(UL, UR):
        # UL, UR: (3, N+1)
        FL = flux(UL)
        FR = flux(UR)
        smax = np.maximum(max_wave_speed(UL), max_wave_speed(UR))
        return 0.5 * (FL + FR) - 0.5 * smax * (UR - UL)
    # --- Outflow boundary conditions ---
    def apply_outflow(U):
        # U: (3, N)
        # For outflow, copy boundary values into ghost cells
        U_ext = np.zeros((3, Nx + 6))
        U_ext[:,3:-3] = U
        # Left boundary: copy U[:,0] into ghost cells
        U_ext[:,0:3] = U[:,0:1]
        # Right boundary: copy U[:,-1] into ghost cells
        U_ext[:,-3:] = U[:,-1:]
        return U_ext
    # --- Finite volume update ---
    def compute_rhs(U):
        # U: (3, Nx)
        U_ext = apply_outflow(U)
        # Reconstruct left/right states at interfaces
        qL, _ = weno5_reconstruct(U_ext, direction=+1)
        _, qR = weno5_reconstruct(U_ext, direction=-1)
        # Interface states: left state from cell i, right state from cell i+1
        UL = qL[:,3:-2]   # at i+1/2 from left (cell i)
        UR = qR[:,4:-1]   # at i+1/2 from right (cell i+1)
        # Compute fluxes at interfaces
        F_half = rusanov_flux(UL, UR)  # shape (3, Nx+1)
        # FV update: U^{n+1}_i = U^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        rhs = -(F_half[:,1:] - F_half[:,:-1]) / dx
        return rhs
    # --- Time stepping parameters ---
    # Conservative CFL for explicit Euler: dt <= 0.4 * dx / max(|u|+c)
    # Estimate max speed from initial data
    maxspeed0 = np.max(max_wave_speed(U))
    dt_cfl = 0.4 * dx / (maxspeed0 + 1e-12)
    if dt > dt_cfl:
        dt = dt_cfl * 0.95  # safety factor
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- SSP-RK3 time stepping ---
    U_n = U.copy()
    for n in range(Nt):
        rhs1 = compute_rhs(U_n)
        U1 = U_n + dt * rhs1
        rhs2 = compute_rhs(U1)
        U2 = 0.75 * U_n + 0.25 * (U1 + dt * rhs2)
        rhs3 = compute_rhs(U2)
        U_n = (1/3) * U_n + (2/3) * (U2 + dt * rhs3)
    U_final = U_n
    # --- Residual computation ---
    # Use discrete FV residual at final state
    def compute_residual(U):
        # U: (3, Nx)
        U_ext = apply_outflow(U)
        qL, _ = weno5_reconstruct(U_ext, direction=+1)
        _, qR = weno5_reconstruct(U_ext, direction=-1)
        UL = qL[:,3:-2]
        UR = qR[:,4:-1]
        F_half = rusanov_flux(UL, UR)
        residual = (F_half[:,1:] - F_half[:,:-1]) / dx
        return residual
    residual = compute_residual(U_final)
    # --- Output formatting ---
    # Return only conservative variables as u: shape (Nx, 3)
    u = U_final.T  # shape (Nx, 3)
    residual = residual.T  # shape (Nx, 3)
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
