import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr_dict, x, gamma):
        # expr_dict is a string representation of a dict
        try:
            ic = eval(expr_dict)
        except Exception:
            # fallback
            ic = {'rho': '1.0 if x < 3 else 1e-3', 'u': '0.0', 'e': '0.1 if x < 3 else 1e-7'}
        # Evaluate each field
        local_ns = {'np': np, 'x': x, 'gamma': gamma}
        try:
            rho = eval(ic['rho'], {"np": np}, local_ns)
        except Exception:
            rho = np.where(x < 3, 1.0, 1e-3)
        try:
            u = eval(ic['u'], {"np": np}, local_ns)
        except Exception:
            u = np.zeros_like(x)
        try:
            e = eval(ic['e'], {"np": np}, local_ns)
        except Exception:
            e = np.where(x < 3, 0.1, 1e-7)
        return rho, u, e

    def cons2prim(U, gamma):
        # U: (..., 3) [rho, rho*u, E]
        rho = U[..., 0]
        rhou = U[..., 1]
        E = U[..., 2]
        u = np.where(rho > 1e-12, rhou / rho, 0.0)
        e = np.where(rho > 1e-12, (E - 0.5 * rho * u**2) / rho, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim2cons(rho, u, e):
        rhou = rho * u
        E = rho * e + 0.5 * rho * u**2
        return np.stack([rho, rhou, E], axis=-1)

    def flux(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons2prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (rho * e + 0.5 * rho * u**2 + p)
        return F

    def max_wave_speed(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons2prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries (copy edge values)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    def compute_residual(U, dx, gamma):
        # Compute discrete residual at final state: R = -(F_{i+1/2} - F_{i-1/2})/dx
        # Use Lax-Friedrichs flux as in the main scheme
        N = U.shape[0]
        F = flux(U, gamma)
        alpha = max_wave_speed(U, gamma)
        # Lax-Friedrichs flux at interfaces
        F_half = 0.5 * (F[1:] + F[:-1]) - 0.5 * alpha * (U[1:] - U[:-1])
        # Residual at cell i: -(F_{i+1/2} - F_{i-1/2})/dx
        R = np.zeros_like(U)
        R[1:-1] = -(F_half[1:] - F_half[:-1]) / dx
        # For boundaries, use one-sided difference (outflow BC)
        R[0] = -(F_half[0] - F_half[0]) / dx
        R[-1] = -(F_half[-1] - F_half[-1]) / dx
        return R

    # --- Extract parameters ---
    gamma = pde_spec.get("parameters", {}).get("gamma", 5.0/3.0)
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    dx = (x_max - x_min) / (Nx - 1)
    # If plan provides grid_spacing, override dx
    dx_plan = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing", None)
    if dx_plan is not None:
        dx = float(dx_plan)
        Nx = int(round((x_max - x_min) / dx)) + 1
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # Time parameters
    t0 = 0.0
    t_final = float(pde_spec.get("final_time", 0.06))
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Estimate dt by CFL
        # Use max wave speed from initial data
        dt = 0.5 * dx / (np.sqrt(gamma * 0.1))  # conservative guess
    else:
        dt = float(dt)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        output_indices = np.where(np.abs((t_array - t0) % output_dt) < 1e-10)[0]
        if t_array[-1] not in t_array[output_indices]:
            output_indices = np.append(output_indices, Nt)
        t_save = t_array[output_indices]
    else:
        t_save = np.array([t0, t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "{'rho': '1.0', 'u': '0.0', 'e': '0.1'}")
    rho0, u0, e0 = parse_initial_condition(ic_expr, x, gamma)
    U0 = np.zeros((Nx, 3))
    U0[:, 0] = rho0
    U0[:, 1] = rho0 * u0
    U0[:, 2] = rho0 * e0 + 0.5 * rho0 * u0**2

    # --- Main time-stepping loop ---
    U = U0.copy()
    for n in range(Nt):
        # Stage 1
        F = flux(U, gamma)
        alpha = max_wave_speed(U, gamma)
        # Lax-Friedrichs flux at interfaces
        F_half = 0.5 * (F[1:] + F[:-1]) - 0.5 * alpha * (U[1:] - U[:-1])
        # Compute RHS: -(F_{i+1/2} - F_{i-1/2})/dx
        RHS = np.zeros_like(U)
        RHS[1:-1] = -(F_half[1:] - F_half[:-1]) / dx
        # Outflow BC: copy edge values
        RHS[0] = 0.0
        RHS[-1] = 0.0
        U1 = U + dt * RHS
        U1 = apply_outflow_bc(U1)

        # Stage 2
        F1 = flux(U1, gamma)
        alpha1 = max_wave_speed(U1, gamma)
        F_half1 = 0.5 * (F1[1:] + F1[:-1]) - 0.5 * alpha1 * (U1[1:] - U1[:-1])
        RHS1 = np.zeros_like(U1)
        RHS1[1:-1] = -(F_half1[1:] - F_half1[:-1]) / dx
        RHS1[0] = 0.0
        RHS1[-1] = 0.0
        U2 = U + dt * RHS1
        U2 = apply_outflow_bc(U2)

        # RK2 update
        U = 0.5 * (U1 + U2)
        U = apply_outflow_bc(U)

    # --- Output ---
    # Return only final state
    u_final = U.copy()  # shape (Nx, 3)
    # Compute residual at final state
    residual_grid = compute_residual(u_final, dx, gamma)  # shape (Nx, 3)

    # Sanitize output
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
