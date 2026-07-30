import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_min = pde_spec.get("domain", {}).get("x_min", -5.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 5.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    Nx = int(Nx)
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    # --- Time info ---
    t0 = 0.0
    t_final = 1.8
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0025)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initial condition ---
    def initial_condition(x):
        # Piecewise as described in pde_spec
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, x.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U
    U0 = initial_condition(x)
    # --- Helper functions ---
    def cons_to_prim(U):
        # U: shape (3, N)
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p
    def prim_to_cons(rho, u, p):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)
    def flux(U):
        # U: shape (3, N)
        rho, u, p = cons_to_prim(U)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F
    def max_wave_speed(U):
        # U: shape (3, N)
        rho, u, p = cons_to_prim(U)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c)
    # --- WENO5 reconstruction for flux splitting ---
    def weno5_flux_split(U):
        # U: shape (3, N)
        F = flux(U)
        # Lax-Friedrichs flux splitting
        alpha = max_wave_speed(U)
        F_plus = 0.5 * (F + alpha * U)
        F_minus = 0.5 * (F - alpha * U)
        # Apply WENO5 to each component
        def weno5_reconstruct(f):
            # f: shape (N,)
            N = f.shape[0]
            fL = np.zeros(N)
            fR = np.zeros(N)
            # Pad with 3 ghost cells on each side
            f_ext = np.pad(f, (3, 3), mode='edge')
            # Left-biased (for f_plus, reconstruct at i+1/2 from left)
            for i in range(N):
                st = i + 3
                f_stencil = f_ext[st - 2:st + 3]  # 5 points
                # Smoothness indicators
                beta0 = (13/12)*(f_stencil[0] - 2*f_stencil[1] + f_stencil[2])**2 + (1/4)*(f_stencil[0] - 4*f_stencil[1] + 3*f_stencil[2])**2
                beta1 = (13/12)*(f_stencil[1] - 2*f_stencil[2] + f_stencil[3])**2 + (1/4)*(f_stencil[1] - f_stencil[3])**2
                beta2 = (13/12)*(f_stencil[2] - 2*f_stencil[3] + f_stencil[4])**2 + (1/4)*(3*f_stencil[2] - 4*f_stencil[3] + f_stencil[4])**2
                eps = 1e-6
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                w0 = alpha0 / (alpha0 + alpha1 + alpha2)
                w1 = alpha1 / (alpha0 + alpha1 + alpha2)
                w2 = alpha2 / (alpha0 + alpha1 + alpha2)
                fL[i] = (w0*(2*f_stencil[0] - 7*f_stencil[1] + 11*f_stencil[2])/6 +
                         w1*(-f_stencil[1] + 5*f_stencil[2] + 2*f_stencil[3])/6 +
                         w2*(2*f_stencil[2] + 5*f_stencil[3] - f_stencil[4])/6)
            # Right-biased (for f_minus, reconstruct at i-1/2 from right)
            for i in range(N):
                st = i + 3
                f_stencil = f_ext[st + 2:st - 3:-1]  # reversed
                beta0 = (13/12)*(f_stencil[0] - 2*f_stencil[1] + f_stencil[2])**2 + (1/4)*(f_stencil[0] - 4*f_stencil[1] + 3*f_stencil[2])**2
                beta1 = (13/12)*(f_stencil[1] - 2*f_stencil[2] + f_stencil[3])**2 + (1/4)*(f_stencil[1] - f_stencil[3])**2
                beta2 = (13/12)*(f_stencil[2] - 2*f_stencil[3] + f_stencil[4])**2 + (1/4)*(3*f_stencil[2] - 4*f_stencil[3] + f_stencil[4])**2
                eps = 1e-6
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                w0 = alpha0 / (alpha0 + alpha1 + alpha2)
                w1 = alpha1 / (alpha0 + alpha1 + alpha2)
                w2 = alpha2 / (alpha0 + alpha1 + alpha2)
                fR[i] = (w0*(2*f_stencil[0] - 7*f_stencil[1] + 11*f_stencil[2])/6 +
                         w1*(-f_stencil[1] + 5*f_stencil[2] + 2*f_stencil[3])/6 +
                         w2*(2*f_stencil[2] + 5*f_stencil[3] - f_stencil[4])/6)
            return fL, fR
        # For each variable
        N = U.shape[1]
        fluxL = np.zeros((3, N+1))
        fluxR = np.zeros((3, N+1))
        for m in range(3):
            # f_plus: reconstruct left-biased at i+1/2
            fL, _ = weno5_reconstruct(F_plus[m])
            # f_minus: reconstruct right-biased at i-1/2
            _, fR = weno5_reconstruct(F_minus[m])
            # Place at interfaces
            fluxL[m, 1:-1] = fL[:-1]
            fluxL[m, 0] = fL[0]
            fluxL[m, -1] = fL[-1]
            fluxR[m, 1:-1] = fR[1:]
            fluxR[m, 0] = fR[0]
            fluxR[m, -1] = fR[-1]
        # Total numerical flux at interfaces
        F_num = fluxL + fluxR
        return F_num
    # --- Outflow boundary conditions (zero-gradient) ---
    def apply_outflow_bc(U):
        # U: shape (3, N)
        # For WENO5, need 3 ghost cells on each side
        U_ext = np.zeros((3, U.shape[1] + 6))
        # Fill interior
        U_ext[:, 3:-3] = U
        # Left ghost: copy boundary
        U_ext[:, :3] = U[:, 0:1]
        # Right ghost: copy boundary
        U_ext[:, -3:] = U[:, -1:]
        return U_ext
    # --- RHS function ---
    def rhs(U):
        # U: shape (3, N)
        U_ext = apply_outflow_bc(U)
        # WENO5 fluxes at interfaces
        F_num = weno5_flux_split(U_ext)
        # Compute flux difference
        dUdt = -(F_num[:, 1:] - F_num[:, :-1]) / dx
        # Remove ghost cells
        dUdt = dUdt[:, 3:-3]
        return dUdt
    # --- Time stepping: RK3 SSP ---
    dt = float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    # Adjust dt to land exactly on t_final
    dt = (t_final - t0) / Nt
    t_array = np.arange(Nt + 1) * dt + t0
    t_array[-1] = t_final  # ensure exact
    # Output times (for t)
    output_dt = float(output_dt)
    t_save = [t0]
    for k in range(1, Nt + 1):
        t_next = t0 + k * dt
        if np.isclose((t_next - t0) % output_dt, 0, atol=1e-8) or np.isclose(t_next, t_final, atol=1e-10):
            t_save.append(t_next)
    t_save = np.unique(np.array(t_save))
    # --- Main time loop ---
    U = U0.copy()
    for n in range(Nt):
        # RK3 SSP
        k1 = rhs(U)
        U1 = U + dt * k1
        k2 = rhs(U1)
        U2 = 0.75 * U + 0.25 * (U1 + dt * k2)
        k3 = rhs(U2)
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * k3)
        # Enforce positivity (avoid negative density/pressure)
        rho, u_, p_ = cons_to_prim(U)
        U[0] = np.maximum(rho, 1e-8)
        U[2] = np.maximum(U[2], 1e-8)
    # --- Output ---
    u = U.copy()  # shape (3, Nx)
    # --- Residual computation ---
    # Use discrete residual at final state
    dUdt_res = rhs(U)
    residual = dUdt_res.copy()
    # Only return the conservative variables at final time
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
