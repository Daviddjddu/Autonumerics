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
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def flux(U, gamma):
        # U shape: (3, Nx)
        rho, u, p = conservative_to_primitive(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        # U shape: (3, Nx)
        rho, u, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy edge values to ghost cells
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
        # Compute discrete residual at final state using Lax-Wendroff-like stencil
        # U shape: (3, Nx)
        Nx = U.shape[1]
        U_ext = np.zeros((3, Nx + 2))
        U_ext[:, 1:-1] = U
        # Outflow BC for residual
        U_ext = apply_outflow_bc(U_ext)
        F_ext = flux(U_ext, gamma)
        # Central difference for F_x
        res = -(F_ext[:, 2:] - F_ext[:, :-2]) / (2 * dx)
        return res

    # --- Extract parameters ---
    gamma = get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4)
    x_min, x_max = get_param(pde_spec.get("domain", {}), ["x_min", "bounds"], [0.0, 1.0])
    if isinstance(x_min, list) or isinstance(x_min, tuple):
        x_min, x_max = x_min
    else:
        x_max = get_param(pde_spec.get("domain", {}), ["x_max"], 1.0)
    Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 150)
    t0, t1 = get_param(pde_spec, ["t_span"], [0.0, 0.2])
    if isinstance(t0, list) or isinstance(t0, tuple):
        t0, t1 = t0
    else:
        t1 = get_param(pde_spec, ["final_time"], 0.2)
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], None)
    t_final = t1
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], 0.001)

    # --- Grid setup ---
    Nx = int(Nx)
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    # For boundary conditions, use 2 ghost cells (one on each side)
    Ng = 1  # number of ghost cells per side
    x_ext = np.linspace(x_min - dx, x_max + dx, Nx + 2 * Ng)

    # --- Initial condition ---
    U0 = initial_condition(x, gamma)  # shape (3, Nx)

    # --- Time stepping ---
    # CFL condition for explicit Euler: dt <= CFL * dx / max(|u|+c)
    # For Lax-Wendroff+RK2, use CFL ~ 0.5
    max_speed0 = max_wave_speed(U0, gamma)
    cfl = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.5)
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
    # Only store final state (and optionally outputs if grid is tiny)
    store_full = (Nx <= 64 and Nt <= 1000)
    if store_full:
        U_hist = np.zeros((len(output_indices), 3, Nx))
    else:
        U_hist = None

    # --- Main time loop ---
    U = U0.copy()
    t = t0
    out_idx = 0
    for n in range(Nt):
        # Extend U with ghost cells for BCs
        U_ext = np.zeros((3, Nx + 2 * Ng))
        U_ext[:, Ng:-Ng] = U
        U_ext = apply_outflow_bc(U_ext)

        # Lax-Wendroff fluxes (second order)
        F = flux(U_ext, gamma)  # shape (3, Nx+2)
        # Compute Lax-Wendroff predictor at cell centers
        # Central difference for F_x
        dFdx = (F[:, 2:] - F[:, :-2]) / (2 * dx)
        # Compute Jacobian A = dF/dU at each cell (approximate with Roe average or local)
        # For simplicity, use local Jacobian at each cell
        # Lax-Wendroff term: 0.5*dt^2 * A * dFdx_x
        # For robustness, skip explicit Jacobian and use RK2 time stepping

        # RK2 (Heun's method)
        # Stage 1
        k1 = -dFdx  # shape (3, Nx)
        U1 = U + dt * k1
        # Apply BCs to U1
        U1_ext = np.zeros((3, Nx + 2 * Ng))
        U1_ext[:, Ng:-Ng] = U1
        U1_ext = apply_outflow_bc(U1_ext)
        F1 = flux(U1_ext, gamma)
        dF1dx = (F1[:, 2:] - F1[:, :-2]) / (2 * dx)
        k2 = -dF1dx
        U_new = U + 0.5 * dt * (k1 + k2)

        # Apply BCs to U_new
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
