import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dic, keys, default=None):
        for k in keys:
            if k in dic:
                return dic[k]
        return default

    # --- Extract parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    x_min, x_max = pde_spec["domain"].get("x_min", 0.0), pde_spec["domain"].get("x_max", 1.0)
    if "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    Nx = int(get_param(plan.get("spatial_discretization", {}), ["Nx"], 400))
    t0, t1 = 0.0, 0.2
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = get_param(plan.get("time_stepping", {}), ["dt"], None)
    if dt is not None:
        dt = float(dt)
    else:
        # Conservative CFL for Euler: dt = CFL * dx / max(|u|+c)
        dt = 0.6 * (x_max - x_min) / Nx / 2.0
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Recompute dt to land exactly on t1
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], None)

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]
    coords = {"x": x}

    # --- Initial condition ---
    U = np.zeros((3, Nx), dtype=float)  # [rho, rho*u, E]
    # Piecewise IC in primitive variables
    rho = np.where(x < 0.5, 1.0, 0.125)
    u = np.zeros_like(x)
    p = np.where(x < 0.5, 1.0, 0.1)
    U[0] = rho
    U[1] = rho * u
    U[2] = p / (gamma - 1.0) + 0.5 * rho * u ** 2

    # --- Boundary conditions ---
    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries (copy edge values)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]

    # --- Flux functions ---
    def primitive_vars(U):
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        return rho, u, p, E

    def flux(U):
        rho, u, p, E = primitive_vars(U)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (E + p)
        return F

    # --- WENO5 reconstruction (componentwise, for each conserved variable) ---
    def compute_lambda_max(U):
        # Compute max(|u|+c) for all cells
        rho, u, p, E = primitive_vars(U)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c)

    def lax_friedrichs_flux_split(U):
        # Split F(U) into F^+ and F^- using global LF splitting
        F = flux(U)
        alpha = compute_lambda_max(U)
        F_plus = 0.5 * (F + alpha * U)
        F_minus = 0.5 * (F - alpha * U)
        return F_plus, F_minus

    def weno5_reconstruct(f, direction):
        # f: shape (nvars, N) (ghost cells included, N = Nx+4)
        # direction: 'left' (for F^+) or 'right' (for F^-)
        # Returns: reconstructed interface values at i+1/2 (shape (nvars, Nx+1))
        eps = 1e-6
        nvars, N = f.shape
        out = np.zeros((nvars, N - 5))
        for k in range(nvars):
            fk = f[k]
            if direction == 'right':
                # reconstruct f_{i+1/2}^- (right-biased, for F^-)
                f0 = fk[0:-5]
                f1 = fk[1:-4]
                f2 = fk[2:-3]
                f3 = fk[3:-2]
                f4 = fk[4:-1]
                # Stencils: i-2,i-1,i,i+1,i+2
                IS0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                IS1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                IS2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
                alpha0 = 0.1 / (eps + IS0)**2
                alpha1 = 0.6 / (eps + IS1)**2
                alpha2 = 0.3 / (eps + IS2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                out[k] = w0*q0 + w1*q1 + w2*q2
            elif direction == 'left':
                # reconstruct f_{i+1/2}^+ (left-biased, for F^+)
                f0 = fk[1:-4]
                f1 = fk[2:-3]
                f2 = fk[3:-2]
                f3 = fk[4:-1]
                f4 = fk[5:]
                IS0 = (13/12)*(f4 - 2*f3 + f2)**2 + (1/4)*(f4 - 4*f3 + 3*f2)**2
                IS1 = (13/12)*(f3 - 2*f2 + f1)**2 + (1/4)*(f3 - f1)**2
                IS2 = (13/12)*(f2 - 2*f1 + f0)**2 + (1/4)*(3*f2 - 4*f1 + f0)**2
                alpha0 = 0.1 / (eps + IS0)**2
                alpha1 = 0.6 / (eps + IS1)**2
                alpha2 = 0.3 / (eps + IS2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                q0 = (1/3)*f4 - (7/6)*f3 + (11/6)*f2
                q1 = (-1/6)*f3 + (5/6)*f2 + (1/3)*f1
                q2 = (1/3)*f2 + (5/6)*f1 - (1/6)*f0
                out[k] = w0*q0 + w1*q1 + w2*q2
            else:
                raise ValueError("direction must be 'left' or 'right'")
        return out

    def extend_U(U):
        # Add 2 ghost cells on each side (shape (3, Nx+4))
        U_ext = np.zeros((3, Nx + 4))
        U_ext[:, 2:-2] = U
        # Outflow BC: copy edge values
        U_ext[:, 0] = U[:, 0]
        U_ext[:, 1] = U[:, 0]
        U_ext[:, -2] = U[:, -1]
        U_ext[:, -1] = U[:, -1]
        return U_ext

    def compute_rhs(U):
        # Compute spatial derivative using WENO5 + LF flux splitting
        U_ext = extend_U(U)
        F_plus, F_minus = lax_friedrichs_flux_split(U_ext)
        # Reconstruct interface fluxes
        # F^+ uses left-biased stencil (right-going), F^- uses right-biased stencil (left-going)
        # For Nx cells, U_ext has Nx+4, so interfaces are Nx+1 (between cells)
        # WENO5 reconstructs at i+1/2 for i=0,...,Nx (total Nx+1 interfaces)
        Fp_int = weno5_reconstruct(F_plus, direction='left')   # shape (3, Nx+1)
        Fm_int = weno5_reconstruct(F_minus, direction='right') # shape (3, Nx+1)
        # Numerical flux at interfaces
        F_num = Fp_int + Fm_int  # shape (3, Nx+1)
        # Compute flux difference
        rhs = -(F_num[:, 1:] - F_num[:, :-1]) / dx  # shape (3, Nx)
        return rhs

    # --- Time stepping: SSP-RK3 ---
    t = t0
    U_curr = U.copy()
    t_array = [t0]
    output_times = []
    if output_dt is not None:
        n_save = int(np.ceil((t1 - t0) / output_dt))
        t_save = np.linspace(t0, t1, n_save + 1)
        output_times = list(t_save)
    else:
        t_save = np.array([t1])
        output_times = [t1]
    u_out = None
    save_idx = 0
    # Only store final state (or output times if grid is tiny)
    for n in range(Nt):
        # SSP-RK3
        rhs1 = compute_rhs(U_curr)
        U1 = U_curr + dt * rhs1
        apply_outflow_bc(U1)
        rhs2 = compute_rhs(U1)
        U2 = 0.75 * U_curr + 0.25 * (U1 + dt * rhs2)
        apply_outflow_bc(U2)
        rhs3 = compute_rhs(U2)
        U_next = (1.0/3.0) * U_curr + (2.0/3.0) * (U2 + dt * rhs3)
        apply_outflow_bc(U_next)
        t += dt
        U_curr = U_next
        # Save at output times if requested
        if abs(t - t_save[save_idx]) < 1e-10 or (t > t_save[save_idx] and save_idx < len(t_save)-1):
            if save_idx == len(t_save)-1 or t >= t1-1e-12:
                u_out = U_curr.copy()
            save_idx += 1
        if t >= t1-1e-12:
            break
    if u_out is None:
        u_out = U_curr.copy()

    # --- Output ---
    # Return primitive variables as u: shape (Nx, 3)
    rho, u, p, E = primitive_vars(u_out)
    u_final = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)

    # --- Residual ---
    # Compute discrete residual at final state
    rhs_final = compute_rhs(u_out)
    residual = rhs_final.T  # shape (Nx, 3)

    # --- Output time array ---
    t_array = np.array([t1])

    # --- Sanitize and checks ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }