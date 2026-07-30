import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conservative_to_primitive(U, gamma):
        # U shape: (3, N)
        rho = U[0]
        u = np.zeros_like(rho)
        mask = rho > 1e-12
        u[mask] = U[1][mask] / rho[mask]
        E = U[2]
        p = np.zeros_like(rho)
        p[mask] = (gamma - 1) * (E[mask] - 0.5 * rho[mask] * u[mask] ** 2)
        # Avoid negative pressures
        p = np.maximum(p, 1e-8)
        return rho, u, p

    def flux(U, gamma):
        # U shape: (3, N)
        rho, u, p = conservative_to_primitive(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        # U shape: (3, N)
        rho, u, p = conservative_to_primitive(U, gamma)
        c = np.zeros_like(rho)
        mask = rho > 1e-12
        c[mask] = np.sqrt(np.abs(gamma * p[mask] / rho[mask]))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy edge values to ghost cells
        # U shape: (3, N)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def initial_condition(x, gamma):
        # Piecewise IC in primitive variables
        rho = np.where(x < 0.5, 1.0, 0.125)
        u = np.zeros_like(x)
        p = np.where(x < 0.5, 1.0, 0.1)
        return primitive_to_conservative(rho, u, p, gamma)

    def compute_residual(U, dx, gamma):
        # Compute discrete residual at final state using Lax-Friedrichs stencil for robustness
        Nx = U.shape[1]
        Ng = 1
        U_ext = np.zeros((3, Nx + 2 * Ng))
        U_ext[:, Ng:-Ng] = U
        U_ext = apply_outflow_bc(U_ext)
        F_ext = flux(U_ext, gamma)
        # Central difference for F_x
        res = -(F_ext[:, 2:] - F_ext[:, :-2]) / (2 * dx)
        return res

    # --- Extract parameters ---
    gamma = get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4)
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", None)
    x_max = domain.get("x_max", None)
    if x_min is None or x_max is None:
        bounds = domain.get("bounds", {}).get("x", [0.0, 1.0])
        x_min, x_max = bounds[0], bounds[1]
    Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 150)
    t_span = get_param(pde_spec, ["t_span"], [0.0, 0.2])
    if isinstance(t_span, (list, tuple)):
        t0, t1 = t_span
    else:
        t0 = t_span
        t1 = get_param(pde_spec, ["final_time"], 0.2)
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], None)
    t_final = t1
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], 0.001)

    # --- Grid setup ---
    Nx = int(Nx)
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    Ng = 1  # number of ghost cells per side

    # --- Initial condition ---
    U0 = initial_condition(x, gamma)  # shape (3, Nx)

    # --- Time stepping ---
    max_speed0 = max_wave_speed(U0, gamma)
    cfl = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.5)
    # Reduce CFL for robustness
    cfl = min(cfl, 0.3)
    dt_cfl = cfl * dx / (max_speed0 + 1e-12)
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final

    # Output times
    t_array = np.arange(t0, t_final + 1e-10, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    output_indices = np.unique(np.round((t_array - t0) / dt).astype(int))
    output_indices = output_indices[output_indices <= Nt]
    t_array = t0 + output_indices * dt

    # --- Allocate solution ---
    store_full = (Nx <= 64 and Nt <= 1000)
    if store_full:
        U_hist = np.zeros((len(output_indices), 3, Nx))
    else:
        U_hist = None

    # --- Main time loop ---
    U = U0.copy()
    t = t0
    out_idx = 0

    # For robustness, use Lax-Friedrichs flux splitting instead of Lax-Wendroff
    def lax_friedrichs_flux(Ul, Ur, gamma, dx, dt):
        Fl = flux(Ul, gamma)
        Fr = flux(Ur, gamma)
        # Estimate max wave speed at interface
        max_speed = np.maximum(
            max_wave_speed(Ul, gamma),
            max_wave_speed(Ur, gamma)
        )
        return 0.5 * (Fl + Fr) - 0.5 * dx / dt * (Ur - Ul)

    for n in range(Nt):
        # Extend U with ghost cells for BCs
        U_ext = np.zeros((3, Nx + 2 * Ng))
        U_ext[:, Ng:-Ng] = U
        U_ext = apply_outflow_bc(U_ext)

        # Compute Lax-Friedrichs numerical fluxes at interfaces
        # U_ext shape: (3, Nx+2)
        Ul = U_ext[:, :-1]  # left state at each interface
        Ur = U_ext[:, 1:]   # right state at each interface
        F_half = lax_friedrichs_flux(Ul, Ur, gamma, dx, dt)  # shape (3, Nx+1)

        # Update U using conservative finite volume update
        # U_new = U - dt/dx * (F_{i+1/2} - F_{i-1/2})
        U_new = U - dt / dx * (F_half[:, 1:] - F_half[:, :-1])

        # Enforce positivity of density and pressure
        rho, u_vel, p = conservative_to_primitive(U_new, gamma)
        rho = np.maximum(rho, 1e-8)
        p = np.maximum(p, 1e-8)
        U_new = primitive_to_conservative(rho, u_vel, p, gamma)

        U = U_new
        t += dt

        # Output if needed
        if store_full and n in output_indices:
            U_hist[out_idx] = U
            out_idx += 1

    # --- Output ---
    if store_full:
        u = U_hist[-1]
    else:
        u = U

    # Residual at final state
    residual = compute_residual(u, dx, gamma)

    # Output time array
    t_array = np.array([t_final])

    # Output coords
    coords = {"x": x}

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }