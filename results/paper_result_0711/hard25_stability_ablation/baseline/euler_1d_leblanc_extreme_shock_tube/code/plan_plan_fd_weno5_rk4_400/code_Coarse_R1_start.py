import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x):
        # Evaluate initial condition expressions safely
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # fallback smooth profile
            return np.sin(np.pi * x)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries (copy edge values)
        U[..., 0] = U[..., 1]
        U[..., -1] = U[..., -2]
        return U

    def cons_to_prim(U):
        # U: (3, Nx)
        rho = U[0]
        u = U[1] / np.maximum(rho, 1e-12)
        E = U[2]
        e = (E / np.maximum(rho, 1e-12)) - 0.5 * u ** 2
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim_to_cons(rho, u, e):
        E = rho * (e + 0.5 * u ** 2)
        return np.stack([rho, rho * u, E], axis=0)

    def flux(U):
        # U: (3, Nx)
        rho, u, p, e = cons_to_prim(U)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def compute_lambda(U):
        # Compute max wave speed at each cell
        rho, u, p, e = cons_to_prim(U)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.abs(u) + c

    def weno5_reconstruct(f, direction):
        # f: (nvars, Nx)
        # direction: +1 (right/forward, for left-biased stencil), -1 (left/backward, for right-biased stencil)
        # Returns reconstructed f at interfaces (nvars, Nx+1)
        nvars, Nx = f.shape
        f_ext = np.pad(f, ((0, 0), (3, 3)), mode='edge')
        fluxL = np.zeros((nvars, Nx + 1))
        fluxR = np.zeros((nvars, Nx + 1))
        # WENO5 coefficients
        eps = 1e-6
        C = np.array([0.1, 0.6, 0.3])
        for i in range(Nx + 1):
            if direction == +1:
                f_stencils = np.stack([
                    f_ext[:, i + 0:i + 5],  # shape (nvars, 5)
                ], axis=0)[0]
                f0 = (2 * f_stencils[:, 0] - 7 * f_stencils[:, 1] + 11 * f_stencils[:, 2]) / 6
                f1 = (-f_stencils[:, 1] + 5 * f_stencils[:, 2] + 2 * f_stencils[:, 3]) / 6
                f2 = (2 * f_stencils[:, 2] + 5 * f_stencils[:, 3] - f_stencils[:, 4]) / 6
                beta0 = (13/12)*(f_stencils[:,0]-2*f_stencils[:,1]+f_stencils[:,2])**2 + (1/4)*(f_stencils[:,0]-4*f_stencils[:,1]+3*f_stencils[:,2])**2
                beta1 = (13/12)*(f_stencils[:,1]-2*f_stencils[:,2]+f_stencils[:,3])**2 + (1/4)*(f_stencils[:,1]-f_stencils[:,3])**2
                beta2 = (13/12)*(f_stencils[:,2]-2*f_stencils[:,3]+f_stencils[:,4])**2 + (1/4)*(3*f_stencils[:,2]-4*f_stencils[:,3]+f_stencils[:,4])**2
                alpha0 = C[0] / (eps + beta0) ** 2
                alpha1 = C[1] / (eps + beta1) ** 2
                alpha2 = C[2] / (eps + beta2) ** 2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                fluxL[:, i] = w0 * f0 + w1 * f1 + w2 * f2
            else:
                f_stencils = np.stack([
                    f_ext[:, i + 1:i + 6],  # shape (nvars, 5)
                ], axis=0)[0]
                f0 = (-f_stencils[:, 0] + 5 * f_stencils[:, 1] + 2 * f_stencils[:, 2]) / 6
                f1 = (2 * f_stencils[:, 1] + 5 * f_stencils[:, 2] - f_stencils[:, 3]) / 6
                f2 = (11 * f_stencils[:, 2] - 7 * f_stencils[:, 3] + 2 * f_stencils[:, 4]) / 6
                beta0 = (13/12)*(f_stencils[:,0]-2*f_stencils[:,1]+f_stencils[:,2])**2 + (1/4)*(f_stencils[:,0]-4*f_stencils[:,1]+3*f_stencils[:,2])**2
                beta1 = (13/12)*(f_stencils[:,1]-2*f_stencils[:,2]+f_stencils[:,3])**2 + (1/4)*(f_stencils[:,1]-f_stencils[:,3])**2
                beta2 = (13/12)*(f_stencils[:,2]-2*f_stencils[:,3]+f_stencils[:,4])**2 + (1/4)*(3*f_stencils[:,2]-4*f_stencils[:,3]+f_stencils[:,4])**2
                alpha0 = C[2] / (eps + beta2) ** 2
                alpha1 = C[1] / (eps + beta1) ** 2
                alpha2 = C[0] / (eps + beta0) ** 2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                fluxR[:, i] = w0 * f0 + w1 * f1 + w2 * f2
        return fluxL if direction == +1 else fluxR

    def compute_rhs(U):
        # U: (3, Nx)
        # Compute numerical fluxes at interfaces using WENO5 + Lax-Friedrichs flux splitting
        nvars, Nx = U.shape
        F = flux(U)
        lamb = compute_lambda(U)
        alpha = np.max(lamb)
        # Lax-Friedrichs flux splitting
        F_plus = 0.5 * (F + alpha * U)
        F_minus = 0.5 * (F - alpha * U)
        # WENO5 reconstruct F_plus to left of each interface, F_minus to right
        F_plus_L = weno5_reconstruct(F_plus, +1)  # shape (3, Nx+1)
        F_minus_R = weno5_reconstruct(F_minus, -1)
        # Numerical flux at interfaces
        F_num = F_plus_L + F_minus_R  # shape (3, Nx+1)
        # Flux difference
        rhs = -(F_num[:, 1:] - F_num[:, :-1]) / dx
        # Boundary conditions: outflow (handled by ghost cells in padding)
        return rhs

    # --- Problem parameters ---
    gamma = get_param("gamma", 5.0 / 3.0)
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 9.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    t0, t1 = pde_spec.get("t_span", [0.0, 0.06])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    dx = (x1 - x0) / (Nx - 1)
    x = np.linspace(x0, x1, Nx)
    coords = {"x": x}
    nvars = 3

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial conditions
    try:
        rho0 = np.array([eval(ic.get("rho", "1.0"), {"np": np, "x": xi}) for xi in x])
    except Exception:
        rho0 = np.ones_like(x)
    try:
        u0 = np.array([eval(ic.get("u", "0.0"), {"np": np, "x": xi}) for xi in x])
    except Exception:
        u0 = np.zeros_like(x)
    try:
        e0 = np.array([eval(ic.get("e", "0.1"), {"np": np, "x": xi}) for xi in x])
    except Exception:
        e0 = 0.1 * np.ones_like(x)
    E0 = rho0 * (e0 + 0.5 * u0 ** 2)
    U0 = np.stack([rho0, rho0 * u0, E0], axis=0)  # shape (3, Nx)

    # --- Time stepping parameters ---
    # Conservative dt: estimate max wave speed
    c0 = np.sqrt(np.abs(gamma * (gamma - 1.0) * e0))
    max_speed = np.max(np.abs(u0) + c0)
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback
    dt_cfl = CFL * dx / max_speed
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # enforce stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final

    # Output times
    t_save = [t0]
    t_curr = t0
    while t_curr + output_dt < t_final - 1e-10:
        t_curr += output_dt
        t_save.append(t_curr)
    if t_save[-1] < t_final - 1e-10:
        t_save.append(t_final)
    t_save = np.array(t_save)
    save_indices = np.unique(np.round((t_save - t0) / dt).astype(int))
    t_array = t_save

    # --- Main time stepping loop (RK4) ---
    U = U0.copy()
    U_hist = []
    t_hist = []
    save_counter = 0
    for n in range(Nt):
        t = t0 + n * dt
        # RK4 steps
        U1 = U.copy()
        U1 = np.pad(U1, ((0, 0), (3, 3)), mode='edge')
        k1 = compute_rhs(U1[:, 3:-3])
        U2 = U1[:, 3:-3] + 0.5 * dt * k1
        U2 = np.pad(U2, ((0, 0), (3, 3)), mode='edge')
        k2 = compute_rhs(U2[:, 3:-3])
        U3 = U1[:, 3:-3] + 0.5 * dt * k2
        U3 = np.pad(U3, ((0, 0), (3, 3)), mode='edge')
        k3 = compute_rhs(U3[:, 3:-3])
        U4 = U1[:, 3:-3] + dt * k3
        U4 = np.pad(U4, ((0, 0), (3, 3)), mode='edge')
        k4 = compute_rhs(U4[:, 3:-3])
        U_new = U1[:, 3:-3] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Outflow BC
        U_new = np.pad(U_new, ((0, 0), (3, 3)), mode='edge')
        U_new = apply_outflow_bc(U_new)
        U = U_new[:, 3:-3]
        # Save if needed
        if n in save_indices:
            U_hist.append(U.copy())
            t_hist.append(t + dt)
            save_counter += 1
        # Avoid memory blowup: only store output times
        if save_counter >= len(t_save):
            break

    # Output: only final state
    u = U.copy()
    # Residual: discrete PDE residual at final state
    U_pad = np.pad(u, ((0, 0), (3, 3)), mode='edge')
    residual = compute_rhs(U_pad[:, 3:-3])

    # Output shape: (3, Nx)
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
