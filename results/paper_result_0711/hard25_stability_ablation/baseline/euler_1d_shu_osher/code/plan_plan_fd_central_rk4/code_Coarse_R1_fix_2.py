import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def get_domain_and_grid(pde_spec, plan):
        # Domain
        x_min = get_param(pde_spec.get("domain", {}), ["x_min"], -5.0)
        x_max = get_param(pde_spec.get("domain", {}), ["x_max"], 5.0)
        bounds = pde_spec.get("domain", {}).get("bounds", {})
        if "x" in bounds:
            x_min, x_max = bounds["x"][0], bounds["x"][1]
        # Grid size
        Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 101)
        return x_min, x_max, Nx

    def get_time_params(pde_spec, plan):
        # Time interval
        t0 = 0.0
        t1 = None
        if "t_span" in pde_spec:
            t0, t1 = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t1 = pde_spec["final_time"]
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t1 = plan["time_stepping"]["t_final"]
        else:
            t1 = 1.0
        # dt and Nt
        dt = get_param(plan.get("time_stepping", {}), ["dt"], None)
        Nt = get_param(plan.get("time_stepping", {}), ["Nt"], None)
        if dt is None and Nt is not None:
            dt = (t1 - t0) / Nt
        elif dt is not None:
            Nt = int(np.ceil((t1 - t0) / dt))
            dt = (t1 - t0) / Nt  # ensure final time is hit exactly
        else:
            dt = 0.001
            Nt = int(np.ceil((t1 - t0) / dt))
            dt = (t1 - t0) / Nt
        return t0, t1, dt, Nt

    def get_gamma(pde_spec):
        gamma = get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4)
        return gamma

    def initial_condition(x, gamma):
        # Piecewise initial condition for Shu-Osher
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, x.size))
        U[0, :] = rho
        U[1, :] = rho * u
        U[2, :] = E
        return U

    def cons_to_prim(U, gamma):
        # U: shape (3, N)
        rho = U[0]
        # Avoid division by zero
        u = np.zeros_like(rho)
        mask = rho > 1e-12
        u[mask] = U[1][mask] / rho[mask]
        E = U[2]
        p = np.zeros_like(rho)
        p[mask] = (gamma - 1) * (E[mask] - 0.5 * rho[mask] * u[mask] ** 2)
        # Clamp negative/NaN pressures
        p = np.maximum(p, 1e-8)
        return rho, u, p

    def prim_to_cons(rho, u, p, gamma):
        U = np.zeros((3, rho.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = p / (gamma - 1) + 0.5 * rho * u ** 2
        return U

    def flux(U, gamma):
        # U: shape (3, N)
        rho, u, p = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        # U: shape (3, N)
        rho, u, p = cons_to_prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries (copy edge values)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def rusanov_flux(Ul, Ur, gamma):
        # Compute Rusanov (local Lax-Friedrichs) flux for Euler
        Fl = flux(Ul, gamma)
        Fr = flux(Ur, gamma)
        # Compute max wave speed at interface
        rho_l, u_l, p_l = cons_to_prim(Ul, gamma)
        c_l = np.sqrt(np.abs(gamma * p_l / np.maximum(rho_l, 1e-12)))
        rho_r, u_r, p_r = cons_to_prim(Ur, gamma)
        c_r = np.sqrt(np.abs(gamma * p_r / np.maximum(rho_r, 1e-12)))
        smax = np.maximum(np.abs(u_l) + c_l, np.abs(u_r) + c_r)
        return 0.5 * (Fl + Fr) - 0.5 * smax * (Ur - Ul)

    def finite_volume_rhs(U, dx, gamma, eps_visc=0.1):
        # U: shape (3, Nx)
        Nx = U.shape[1]
        # Reconstruct left/right states at interfaces using minmod slope limiter (MUSCL)
        Ul = np.zeros((3, Nx+1))
        Ur = np.zeros((3, Nx+1))
        # Extend U for ghost cells for boundary
        U_ext = np.zeros((3, Nx+4))
        U_ext[:, 2:-2] = U
        # Outflow BC: copy edge values
        U_ext[:, 0] = U_ext[:, 2]
        U_ext[:, 1] = U_ext[:, 2]
        U_ext[:, -2] = U_ext[:, -3]
        U_ext[:, -1] = U_ext[:, -3]
        # MUSCL reconstruction
        for m in range(3):
            duL = U_ext[m, 2:-2] - U_ext[m, 1:-3]
            duR = U_ext[m, 3:-1] - U_ext[m, 2:-2]
            slope = minmod(duL, duR)
            Ul[m, 1:-1] = U_ext[m, 2:-2] - 0.5 * slope
            Ur[m, 1:-1] = U_ext[m, 2:-2] + 0.5 * slope
            # For boundaries, just copy
            Ul[m, 0] = U_ext[m, 2]
            Ur[m, 0] = U_ext[m, 2]
            Ul[m, -1] = U_ext[m, -3]
            Ur[m, -1] = U_ext[m, -3]
        # Compute fluxes at interfaces
        F_half = np.zeros((3, Nx+1))
        for i in range(Nx+1):
            F_half[:, i] = rusanov_flux(Ur[:, i-1] if i > 0 else Ul[:, i], Ul[:, i], gamma) if i == 0 else rusanov_flux(Ur[:, i-1], Ul[:, i], gamma)
        # FV update
        rhsU = np.zeros_like(U)
        rhsU = -(F_half[:, 1:] - F_half[:, :-1]) / dx
        # Add artificial viscosity (Laplacian, second order)
        for m in range(3):
            rhsU[m, 1:-1] += eps_visc * (U[m, 2:] - 2 * U[m, 1:-1] + U[m, :-2]) / dx**2
        return rhsU

    # --- Main setup ---
    x_min, x_max, Nx = get_domain_and_grid(pde_spec, plan)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    gamma = get_gamma(pde_spec)
    t0, t1, dt, Nt = get_time_params(pde_spec, plan)
    t_array = np.linspace(t0, t1, Nt + 1)
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], None)
    # For memory safety, only store final state unless grid is tiny
    store_full_time = False

    # --- Initial condition ---
    U = initial_condition(x, gamma)  # shape (3, Nx)

    # --- Stability check and dt reduction if needed ---
    # CFL for explicit FV: dt < CFL * dx / max_wave_speed
    CFL = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.3)
    max_speed = max_wave_speed(U, gamma)
    dt_cfl = CFL * dx / (max_speed + 1e-12)
    if dt > dt_cfl:
        dt = dt_cfl
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure final time is hit exactly

    # --- Time stepping (RK4) ---
    eps_visc = 0.1  # Artificial viscosity coefficient (lower for FV)
    for n in range(Nt):
        U0 = U.copy()
        U0 = apply_outflow_bc(U0)
        k1 = finite_volume_rhs(U0, dx, gamma, eps_visc)
        U1 = U0 + 0.5 * dt * k1
        U1 = apply_outflow_bc(U1)
        k2 = finite_volume_rhs(U1, dx, gamma, eps_visc)
        U2 = U0 + 0.5 * dt * k2
        U2 = apply_outflow_bc(U2)
        k3 = finite_volume_rhs(U2, dx, gamma, eps_visc)
        U3 = U0 + dt * k3
        U3 = apply_outflow_bc(U3)
        k4 = finite_volume_rhs(U3, dx, gamma, eps_visc)
        U = U0 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        U = apply_outflow_bc(U)
        # Clamp negative densities/energies to avoid underflow
        U[0] = np.maximum(U[0], 1e-8)
        U[2] = np.maximum(U[2], 1e-8)

    # --- Output: final state ---
    u = U.copy()  # shape (3, Nx)

    # --- Residual computation ---
    # Compute residual as discrete PDE at final state
    # residual = U_t + FV_rhs(U)
    if Nt > 1:
        # Rewind one step to get U_prev
        U_prev = initial_condition(x, gamma)
        for n in range(Nt - 1):
            U0 = U_prev.copy()
            U0 = apply_outflow_bc(U0)
            k1 = finite_volume_rhs(U0, dx, gamma, eps_visc)
            U1 = U0 + 0.5 * dt * k1
            U1 = apply_outflow_bc(U1)
            k2 = finite_volume_rhs(U1, dx, gamma, eps_visc)
            U2 = U0 + 0.5 * dt * k2
            U2 = apply_outflow_bc(U2)
            k3 = finite_volume_rhs(U2, dx, gamma, eps_visc)
            U3 = U0 + dt * k3
            U3 = apply_outflow_bc(U3)
            k4 = finite_volume_rhs(U3, dx, gamma, eps_visc)
            U_prev = U0 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            U_prev = apply_outflow_bc(U_prev)
            U_prev[0] = np.maximum(U_prev[0], 1e-8)
            U_prev[2] = np.maximum(U_prev[2], 1e-8)
        U_t = (U - U_prev) / dt
        rhsU = finite_volume_rhs(U, dx, gamma, eps_visc)
        residual_grid = U_t + rhsU
    else:
        rhsU = finite_volume_rhs(U, dx, gamma, eps_visc)
        residual_grid = rhsU

    # --- Output formatting ---
    coords = {"x": x}
    t_out = np.array([t1])
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }