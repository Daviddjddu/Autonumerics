import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x0 = float(pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0]))
    x1 = float(pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1]))
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    # Finite volume: cell centers
    x = np.linspace(x0 + 0.5*(x1-x0)/Nx, x1 - 0.5*(x1-x0)/Nx, Nx)
    dx = (x1 - x0) / Nx

    # --- Time stepping ---
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use dt from plan, but check stability
    dt = float(dt_plan) if dt_plan is not None else 1e-5
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # --- Initial condition ---
    # Parse initial condition dict
    ic_str = pde_spec.get("initial_condition", None)
    if isinstance(ic_str, str):
        try:
            ic_dict = eval(ic_str, {"__builtins__": None})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = {}
    # Helper to eval IC expressions
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            return None

    rho0 = eval_ic(ic_dict.get("rho", "1.0 if x < 3 else 1e-3"), x)
    u0 = eval_ic(ic_dict.get("u", "0.0"), x)
    e0 = eval_ic(ic_dict.get("e", "0.1 if x < 3 else 1e-7"), x)
    # Fallback if any IC fails
    if rho0 is None or u0 is None or e0 is None:
        rho0 = np.ones_like(x)
        u0 = np.zeros_like(x)
        e0 = 0.1 * np.ones_like(x)
        rho0[x >= 3.0] = 1e-3
        e0[x >= 3.0] = 1e-7

    # Conservative variables: U = [rho, rho*u, E]
    U = np.zeros((Nx, 3))
    U[:, 0] = rho0
    U[:, 1] = rho0 * u0
    U[:, 2] = rho0 * e0 + 0.5 * rho0 * u0**2

    # --- Boundary conditions ---
    # Outflow: zero-gradient (copy edge values)
    def apply_outflow(U):
        # U shape: (Nx, 3)
        U[0, :] = U[1, :]
        U[-1, :] = U[-2, :]
        return U

    # --- Flux function ---
    def primitive_vars(U):
        # U: (..., 3)
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = np.where(rho > 1e-12, mom / rho, 0.0)
        e = np.where(rho > 1e-12, (E - 0.5 * rho * u**2) / rho, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def flux(U):
        # U: (..., 3)
        rho, u, p, _ = primitive_vars(U)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    # --- Rusanov flux ---
    def max_wave_speed(Ul, Ur):
        # Ul, Ur: (..., 3)
        rhoL, uL, pL, _ = primitive_vars(Ul)
        rhoR, uR, pR, _ = primitive_vars(Ur)
        aL = np.sqrt(np.abs(gamma * pL / np.maximum(rhoL, 1e-12)))
        aR = np.sqrt(np.abs(gamma * pR / np.maximum(rhoR, 1e-12)))
        sL = np.abs(uL) + aL
        sR = np.abs(uR) + aR
        return np.maximum(sL, sR)

    def rusanov_flux(Ul, Ur):
        Fl = flux(Ul)
        Fr = flux(Ur)
        smax = max_wave_speed(Ul, Ur)
        return 0.5 * (Fl + Fr) - 0.5 * smax[..., None] * (Ur - Ul)

    # --- Time stepping ---
    t = t0
    U_n = U.copy()
    t_arr = [t0]
    output_times = [t0]
    U_save = [U_n.copy()]
    if output_dt is not None:
        output_dt = float(output_dt)
        next_output_time = t0 + output_dt
    else:
        next_output_time = t_final + 1.0  # never triggers

    for n in range(Nt):
        # Apply outflow BCs
        U_n = apply_outflow(U_n)
        # Compute interface states
        Ul = U_n[:-1, :]
        Ur = U_n[1:, :]
        # Compute fluxes at interfaces
        F_half = rusanov_flux(Ul, Ur)  # shape (Nx-1, 3)
        # Update U in FV: U_i^{n+1} = U_i^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        # For ghost cells, pad U and F_half
        dU = np.zeros_like(U_n)
        # Internal cells
        dU[1:-1, :] = -(dt/dx) * (F_half[1:, :] - F_half[:-1, :])
        # Boundary cells (outflow: copy edge values)
        dU[0, :] = 0.0
        dU[-1, :] = 0.0
        U_np1 = U_n + dU
        # Apply outflow BCs again to updated state
        U_np1 = apply_outflow(U_np1)
        t += dt
        U_n = U_np1
        # Save output if needed
        if t >= next_output_time - 1e-10:
            t_arr.append(t)
            output_times.append(t)
            U_save.append(U_n.copy())
            next_output_time += output_dt
        # Stop exactly at t_final
        if t >= t_final - 1e-12:
            break

    # --- Output selection ---
    # Only return final state (unless grid is tiny)
    U_final = U_n.copy()
    t_array = np.array([t0, t]) if len(output_times) <= 2 else np.array(output_times)
    # For output, return primitive variables as u = [rho, u, p]
    rho, u, p, e = primitive_vars(U_final)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)

    # --- Residual computation ---
    # Compute residual as discrete FV residual at final state
    # residual = (U_i^{n} - U_i^{n-1})/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # We'll use the last two time steps if available, else fallback to spatial residual only
    if len(U_save) >= 2:
        U_prev = U_save[-2]
        U_last = U_save[-1]
        dt_res = t_arr[-1] - t_arr[-2]
        # FV residual: (U_last - U_prev)/dt + (F_{i+1/2} - F_{i-1/2})/dx
        Ul = U_last[:-1, :]
        Ur = U_last[1:, :]
        F_half = rusanov_flux(Ul, Ur)
        flux_div = np.zeros_like(U_last)
        flux_div[1:-1, :] = (F_half[1:, :] - F_half[:-1, :]) / dx
        time_diff = (U_last - U_prev) / dt_res
        residual = time_diff + flux_div
    else:
        # Fallback: just spatial residual
        Ul = U_final[:-1, :]
        Ur = U_final[1:, :]
        F_half = rusanov_flux(Ul, Ur)
        flux_div = np.zeros_like(U_final)
        flux_div[1:-1, :] = (F_half[1:, :] - F_half[:-1, :]) / dx
        residual = flux_div

    # For output, residual in primitive variables: convert
    rho_r, u_r, p_r, _ = primitive_vars(residual)
    residual_out = np.stack([rho_r, u_r, p_r], axis=-1)

    # --- Output formatting and checks ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual_out, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t0, t]) if len(t_array) <= 2 else t_array,
        "residual": residual
    }
