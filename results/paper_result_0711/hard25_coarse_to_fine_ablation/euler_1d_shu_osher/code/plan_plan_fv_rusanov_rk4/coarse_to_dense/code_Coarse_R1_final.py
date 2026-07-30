import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def initialize_grid():
        # Domain bounds
        x_min = get_param(pde_spec.get("domain", {}), ["x_min"], -5.0)
        x_max = get_param(pde_spec.get("domain", {}), ["x_max"], 5.0)
        Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 101)
        x = np.linspace(x_min, x_max, Nx)
        dx = (x_max - x_min) / (Nx - 1)
        return x, dx, Nx

    def initialize_time():
        # Use explicit t_span/final_time from pde_spec if present
        t0 = 0.0
        t_final = None
        if "t_span" in pde_spec:
            t0, t_final = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t_final = pde_spec["final_time"]
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t_final = plan["time_stepping"]["t_final"]
        else:
            t_final = 1.0
        # dt from plan or conservative CFL
        dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], None)
        output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], None)
        return t0, t_final, dt_plan, output_dt

    def initialize_U(x, gamma):
        # Piecewise initial condition
        rho = np.zeros_like(x)
        u = np.zeros_like(x)
        p = np.zeros_like(x)
        mask_left = x < -4
        mask_right = ~mask_left
        # Left state
        rho[mask_left] = 3.857143
        u[mask_left] = 2.629369
        p[mask_left] = 10.333333
        # Right state
        rho[mask_right] = 1 + 0.2 * np.sin(5 * x[mask_right])
        u[mask_right] = 0.0
        p[mask_right] = 1.0
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, x.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    def cons_to_prim(U, gamma):
        # U: shape (3, N)
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def prim_to_cons(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, rho.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    def flux(U, gamma):
        # U: (3, N)
        rho, u, p = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        # U: (3, N)
        rho, u, p = cons_to_prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy edge cell to ghost)
        # U: (3, N)
        U_bc = np.zeros((3, U.shape[1] + 2))
        U_bc[:, 1:-1] = U
        U_bc[:, 0] = U[:, 0]
        U_bc[:, -1] = U[:, -1]
        return U_bc

    def rusanov_flux(U_L, U_R, gamma):
        # U_L, U_R: (3, N)
        F_L = flux(U_L, gamma)
        F_R = flux(U_R, gamma)
        # Compute max wave speed at each interface
        rho_L, u_L, p_L = cons_to_prim(U_L, gamma)
        c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
        s_L = np.abs(u_L) + c_L
        rho_R, u_R, p_R = cons_to_prim(U_R, gamma)
        c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
        s_R = np.abs(u_R) + c_R
        s_max = np.maximum(s_L, s_R)
        fluxes = 0.5 * (F_L + F_R) - 0.5 * s_max * (U_R - U_L)
        return fluxes

    def compute_rhs(U, dx, gamma):
        # U: (3, N)
        # Apply outflow BCs (ghost cells)
        U_bc = apply_outflow_bc(U)
        # Compute interface fluxes
        U_L = U_bc[:, :-1]
        U_R = U_bc[:, 1:]
        num_flux = rusanov_flux(U_L, U_R, gamma)  # (3, N+1)
        # FV update: dU/dt = -(F_{i+1/2} - F_{i-1/2}) / dx
        rhs = -(num_flux[:, 1:] - num_flux[:, :-1]) / dx
        return rhs

    def compute_residual(U, dx, gamma):
        # Discrete residual: -(F_{i+1/2} - F_{i-1/2}) / dx
        return compute_rhs(U, dx, gamma)

    # --- Main logic ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    x, dx, Nx = initialize_grid()
    t0, t_final, dt_plan, output_dt = initialize_time()
    U = initialize_U(x, gamma)
    # Time stepping parameters
    # Conservative dt: use plan's dt if safe, else compute from CFL
    cfl = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.45)
    max_speed = max_wave_speed(U, gamma)
    dt_cfl = cfl * dx / (max_speed + 1e-12)
    dt = dt_plan if dt_plan is not None and dt_plan < 1.1 * dt_cfl else min(dt_cfl, 0.002)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    if output_dt is not None and output_dt > 0:
        t_save = np.arange(t0, t_final + 1e-10, output_dt)
        save_indices = set([int(round((t - t0) / dt)) for t in t_save])
    else:
        t_save = np.array([t0, t_final])
        save_indices = set([0, Nt])
    t_array = []
    U_save = []
    t = t0
    # Only store final state unless grid is tiny
    store_full = (Nx <= 64 and Nt <= 100)
    # --- Time integration: RK4 ---
    for n in range(Nt + 1):
        if n in save_indices or (store_full and n % max(1, Nt // 100) == 0):
            t_array.append(t)
            U_save.append(U.copy())
        if n == Nt:
            break
        # RK4 steps
        k1 = compute_rhs(U, dx, gamma)
        k2 = compute_rhs(U + 0.5 * dt * k1, dx, gamma)
        k3 = compute_rhs(U + 0.5 * dt * k2, dx, gamma)
        k4 = compute_rhs(U + dt * k3, dx, gamma)
        U = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Enforce positivity (density, pressure)
        rho, u_, p_ = cons_to_prim(U, gamma)
        rho = np.maximum(rho, 1e-8)
        p_ = np.maximum(p_, 1e-8)
        U = prim_to_cons(rho, u_, p_, gamma)
        t += dt
    # Output
    t_array = np.array(t_array)
    U_save = np.array(U_save)
    # Only return final state unless grid is tiny
    U_final = U if not store_full else U_save[-1]
    # Output shape: (3, Nx)
    # Return as (Nx, 3) for user-friendliness? No, keep (3, Nx) for residual, then output as (Nx, 3)
    u = U_final.T  # (Nx, 3): columns are [rho, rho*u, E]
    # Residual at final state
    residual_grid = compute_residual(U_final, dx, gamma).T  # (Nx, 3)
    # Output coordinates
    coords = {"x": x}
    # Output t_array: only output times, not all steps
    # If only final state, t_array = [t_final]
    if not store_full:
        t_array = np.array([t_final])
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
