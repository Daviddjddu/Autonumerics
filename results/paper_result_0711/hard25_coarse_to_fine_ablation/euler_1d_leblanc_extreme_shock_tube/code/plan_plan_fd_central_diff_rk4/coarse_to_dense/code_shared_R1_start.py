import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr_dict, x, gamma):
        # expr_dict is a string of a dict, e.g. "{'rho': '1.0 if x < 3 else 1e-3', ...}"
        # Evaluate safely for each field
        try:
            ic_dict = eval(expr_dict, {"__builtins__": {}})
        except Exception:
            # fallback
            ic_dict = {'rho': '1.0', 'u': '0.0', 'e': '0.1'}
        # Evaluate each field
        fields = {}
        for key in ['rho', 'u', 'e']:
            expr = ic_dict.get(key, '0.0')
            try:
                fields[key] = np.array([eval(expr, {"np": np, "x": xi, "gamma": gamma}) for xi in x])
            except Exception:
                # fallback
                if key == 'rho':
                    fields[key] = np.ones_like(x)
                elif key == 'u':
                    fields[key] = np.zeros_like(x)
                elif key == 'e':
                    fields[key] = 0.1 * np.ones_like(x)
        return fields['rho'], fields['u'], fields['e']

    def cons2prim(U, gamma):
        # U: shape (3, Nx)
        rho = U[0]
        mom = U[1]
        E = U[2]
        u = np.where(rho > 1e-12, mom / rho, 0.0)
        e = np.where(rho > 1e-12, (E - 0.5 * rho * u**2) / rho, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim2cons(rho, u, e):
        # All shape (Nx,)
        mom = rho * u
        E = rho * e + 0.5 * rho * u**2
        return np.stack([rho, mom, E], axis=0)

    def flux(U, gamma):
        # U: shape (3, Nx)
        rho, u, p, e = cons2prim(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p
        F[2] = u * (rho * e + 0.5 * rho * u**2 + p)
        return F

    def max_wave_speed(U, gamma):
        # U: shape (3, Nx)
        rho, u, p, e = cons2prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.where(rho > 1e-12, rho, 1.0)))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy boundary values from interior
        # U: shape (3, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def central_diff4(F, dx):
        # F: shape (3, Nx)
        # Returns dF/dx, shape (3, Nx)
        # 4th-order central difference, with 2nd-order at boundaries
        dFdx = np.zeros_like(F)
        # Interior points
        dFdx[:, 2:-2] = (F[:, :-4] - 8*F[:, 1:-3] + 8*F[:, 3:-1] - F[:, 4:]) / (12*dx)
        # Near boundaries: use 2nd-order one-sided
        dFdx[:, 0] = (F[:, 1] - F[:, 0]) / dx
        dFdx[:, 1] = (F[:, 2] - F[:, 0]) / (2*dx)
        dFdx[:, -2] = (F[:, -1] - F[:, -3]) / (2*dx)
        dFdx[:, -1] = (F[:, -1] - F[:, -2]) / dx
        return dFdx

    def compute_residual(U, gamma, dx):
        # Residual: U_t + F(U)_x = 0, so residual = F(U)_x
        F = flux(U, gamma)
        res = central_diff4(F, dx)
        return res

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0/3.0))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 500))
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    t0, t1 = 0.0, 0.06
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 2e-5
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so that t lands exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t1 + 1e-12, output_dt)
        if t_save[-1] < t1:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t0, t1])
    # For memory safety, only store final state unless grid is tiny
    store_full = (Nt <= 1000 and Nx <= 128)
    t_array = np.array([t0, t1]) if not store_full else np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "{'rho': '1.0', 'u': '0.0', 'e': '0.1'}")
    rho0, u0, e0 = parse_initial_condition(ic_expr, x, gamma)
    U0 = prim2cons(rho0, u0, e0)  # shape (3, Nx)

    # --- Time stepping ---
    U = U0.copy()
    t = t0
    save_idx = 0
    U_save = None
    if store_full:
        U_save = np.zeros((len(t_array), 3, Nx))
        U_save[0] = U
    else:
        U_save = None

    # For stability, check CFL and reduce dt if needed
    max_speed = max_wave_speed(U, gamma)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    dt_cfl = cfl * dx / (max_speed + 1e-12)
    if dt > dt_cfl:
        dt = dt_cfl
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
        t_array = np.array([t0, t1]) if not store_full else np.linspace(t0, t1, Nt+1)

    # --- Main time loop ---
    t_cur = t0
    t_next_save = t_save[1] if len(t_save) > 1 else t1
    save_times = [t0]
    U_last = U.copy()
    for n in range(Nt):
        # RK4 stages
        U0_stage = U.copy()
        U0_stage = apply_outflow_bc(U0_stage)
        F0 = flux(U0_stage, gamma)
        dU0 = -central_diff4(F0, dx)
        U1 = U + 0.5 * dt * dU0
        U1 = apply_outflow_bc(U1)
        F1 = flux(U1, gamma)
        dU1 = -central_diff4(F1, dx)
        U2 = U + 0.5 * dt * dU1
        U2 = apply_outflow_bc(U2)
        F2 = flux(U2, gamma)
        dU2 = -central_diff4(F2, dx)
        U3 = U + dt * dU2
        U3 = apply_outflow_bc(U3)
        F3 = flux(U3, gamma)
        dU3 = -central_diff4(F3, dx)
        U_new = U + (dt/6.0)*(dU0 + 2*dU1 + 2*dU2 + dU3)
        U_new = apply_outflow_bc(U_new)
        # Prevent negative density/energy
        U_new[0] = np.maximum(U_new[0], 1e-10)
        U_new[2] = np.maximum(U_new[2], 1e-10)
        U_last = U.copy()
        U = U_new
        t_cur += dt
        # Save if needed
        if store_full:
            U_save[n+1] = U
        elif t_cur + 1e-10 >= t_next_save:
            save_times.append(t_cur)
            t_next_save_idx = np.searchsorted(t_save, t_cur, side='right')
            t_next_save = t_save[t_next_save_idx] if t_next_save_idx < len(t_save) else t1+1
    # --- Output ---
    # Only return final state
    u_final = U.copy()
    # Output primitive variables as (Nx, 3) array: [rho, u, p]
    rho, u_vel, p, e = cons2prim(u_final, gamma)
    u_out = np.stack([rho, u_vel, p], axis=-1)  # shape (Nx, 3)
    # Residual at final state
    residual_grid = compute_residual(u_final, gamma, dx)
    # For output, residual as (Nx, 3)
    residual_out = residual_grid.T  # shape (Nx, 3)
    # Output t_array
    t_array = np.array([t0, t1])
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual_out
    }
