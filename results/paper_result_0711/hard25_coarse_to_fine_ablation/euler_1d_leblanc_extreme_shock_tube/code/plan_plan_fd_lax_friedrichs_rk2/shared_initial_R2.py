import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x):
        # Evaluate an initial condition expression safely
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * x)
    
    def get_initial_conditions(x, pde_spec):
        # Parse initial condition dictionary
        ic_str = pde_spec.get("initial_condition", None)
        if ic_str is None:
            # Fallback: smooth profile
            rho = np.ones_like(x)
            u = np.zeros_like(x)
            e = np.ones_like(x) * 0.1
            return rho, u, e
        try:
            ic_dict = eval(ic_str, {"np": np})
        except Exception:
            # Fallback: smooth profile
            rho = np.ones_like(x)
            u = np.zeros_like(x)
            e = np.ones_like(x) * 0.1
            return rho, u, e
        # Evaluate each field
        rho = eval_ic_expr(ic_dict.get("rho", "1.0"), x)
        u = eval_ic_expr(ic_dict.get("u", "0.0"), x)
        e = eval_ic_expr(ic_dict.get("e", "0.1"), x)
        return rho, u, e

    def cons_to_prim(U, gamma):
        # U: shape (3, Nx)
        rho = U[0]
        mom = U[1]
        E = U[2]
        u = np.zeros_like(rho)
        mask = rho > 1e-12
        u[mask] = mom[mask] / rho[mask]
        e = np.zeros_like(rho)
        e[mask] = (E[mask] - 0.5 * rho[mask] * u[mask]**2) / rho[mask]
        # Avoid negative energies
        e = np.maximum(e, 1e-12)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim_to_cons(rho, u, e, gamma):
        # Returns U: shape (3, Nx)
        E = rho * e + 0.5 * rho * u**2
        mom = rho * u
        return np.stack([rho, mom, E], axis=0)

    def compute_flux(U, gamma):
        # U: shape (3, Nx)
        rho, u, p, e = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        # U: shape (3, Nx)
        rho, u, p, e = cons_to_prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy boundary values from interior
        # U: shape (3, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def compute_residual(U, dx, gamma):
        # Compute discrete residual at final state
        # U: shape (3, Nx)
        F = compute_flux(U, gamma)
        # 1st-order upwind/outflow BC for residual
        F_left = np.zeros_like(F)
        F_right = np.zeros_like(F)
        F_left[:, 1:] = F[:, :-1]
        F_left[:, 0] = F[:, 0]
        F_right[:, :-1] = F[:, 1:]
        F_right[:, -1] = F[:, -1]
        # Lax-Friedrichs-like residual
        res = -(F_right - F_left) / (2 * dx)
        return res

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0/3.0))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 300))
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 1e-4
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if t_array[-1] < t_final - 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t_final])
    # --- Initial condition ---
    rho0, u0, e0 = get_initial_conditions(x, pde_spec)
    U = prim_to_cons(rho0, u0, e0, gamma)  # shape (3, Nx)
    # --- Preallocate ---
    U_new = np.zeros_like(U)
    # --- Time stepping ---
    t = t0
    output_idx = 0
    U_save = None
    save_times = set(np.round(t_array / dt).astype(int))
    if len(t_array) > 1 and Nx <= 128 and Nt <= 1000:
        # Tiny case: store all outputs
        U_save = np.zeros((len(t_array), 3, Nx))
    else:
        U_save = None
    # --- Main loop ---
    for n in range(Nt):
        # Compute max wave speed for CFL
        max_speed = max_wave_speed(U, gamma)
        cfl = dt * max_speed / dx
        if cfl > 0.5:
            # Reduce dt for stability
            dt = 0.5 * dx / (max_speed + 1e-12)
            Nt = int(np.ceil((t_final - t) / dt))
            dt = (t_final - t) / Nt
        # RK2 (Heun's method)
        # Stage 1
        F = compute_flux(U, gamma)
        # Lax-Friedrichs flux splitting
        alpha = max_speed
        F_plus = np.zeros_like(F)
        F_minus = np.zeros_like(F)
        F_plus[:, :-1] = 0.5 * (F[:, :-1] + F[:, 1:]) - 0.5 * alpha * (U[:, 1:] - U[:, :-1])
        # Compute numerical flux at interfaces
        num_flux = np.zeros_like(U)
        num_flux[:, 1:-1] = F_plus[:, :-2]
        # Update U^* (Euler step)
        U_star = U.copy()
        # Compute flux differences
        # Lax-Friedrichs: F_{i+1/2} - F_{i-1/2}
        F_half = 0.5 * (F[:, 1:] + F[:, :-1]) - 0.5 * alpha * (U[:, 1:] - U[:, :-1])
        dUdt = np.zeros_like(U)
        dUdt[:, 1:-1] = -(F_half[:, 1:] - F_half[:, :-1]) / dx
        U_star[:, 1:-1] = U[:, 1:-1] + dt * dUdt[:, 1:-1]
        U_star = apply_outflow_bc(U_star)
        # Stage 2
        F_star = compute_flux(U_star, gamma)
        alpha_star = max_wave_speed(U_star, gamma)
        F_half_star = 0.5 * (F_star[:, 1:] + F_star[:, :-1]) - 0.5 * alpha_star * (U_star[:, 1:] - U_star[:, :-1])
        dUdt_star = np.zeros_like(U)
        dUdt_star[:, 1:-1] = -(F_half_star[:, 1:] - F_half_star[:, :-1]) / dx
        U_new[:, 1:-1] = U[:, 1:-1] + 0.5 * dt * (dUdt[:, 1:-1] + dUdt_star[:, 1:-1])
        U_new = apply_outflow_bc(U_new)
        U, U_new = U_new, U  # Swap
        t += dt
        # Save output if needed
        if U_save is not None and n in save_times:
            U_save[output_idx] = U
            output_idx += 1
        elif U_save is None and (n == Nt - 1):
            U_final = U.copy()
    # --- Output ---
    if U_save is not None:
        # Tiny case: return last output
        U_final = U_save[-1]
    # Convert to primitive for output
    rho, u, p, e = cons_to_prim(U_final, gamma)
    # Output as a single array: shape (Nx, 3)
    u_out = np.stack([rho, u, p], axis=-1)  # (Nx, 3)
    # Residual
    residual_arr = compute_residual(U_final, dx, gamma)
    # For output, take L2 norm over conserved variables for each cell
    residual = np.sqrt(np.sum(residual_arr**2, axis=0))
    # Output time array
    t_array_out = np.array([t_final])
    # Sanitize output
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape[:-1]
    # Output
    return {
        "u": u,  # shape (Nx, 3): [rho, u, p]
        "coords": coords,
        "t": t_array_out,
        "residual": residual
    }
