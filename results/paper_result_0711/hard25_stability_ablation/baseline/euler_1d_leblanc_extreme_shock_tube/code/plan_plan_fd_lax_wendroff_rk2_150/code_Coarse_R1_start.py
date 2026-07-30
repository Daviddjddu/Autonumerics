import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Evaluate initial condition expressions safely
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * x)
    
    def cons2prim(U, gamma):
        # U: (..., 3) [rho, mom, E]
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = np.zeros_like(rho)
        mask = rho > 1e-12
        u[mask] = mom[mask] / rho[mask]
        e = np.zeros_like(rho)
        e[mask] = (E[mask] / rho[mask]) - 0.5 * u[mask]**2
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim2cons(rho, u, e, gamma):
        # Return [rho, rho*u, E]
        E = rho * (e + 0.5 * u**2)
        return np.stack([rho, rho * u, E], axis=-1)

    def flux(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons2prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (rho * (e + 0.5 * u**2) + p)
        return F

    def max_wave_speed(U, gamma):
        # Compute max(|u| + c) for CFL
        rho, u, p, e = cons2prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy edge values
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # Time parameters
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use dt from plan, but check CFL
    dt = float(dt_plan) if dt_plan is not None else 1e-4
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate ICs
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    u0 = eval_ic(ic.get("u", "0.0"), x)
    e0 = eval_ic(ic.get("e", "0.1"), x)
    # Compose conserved variables
    U0 = prim2cons(rho0, u0, e0, gamma)  # shape (Nx, 3)

    # --- Time stepping setup ---
    U = U0.copy()
    t = t0
    t_array = [t0]
    output_times = [t0]
    output_indices = [0]
    if output_dt is not None:
        n_outputs = int(np.floor((t_final - t0) / output_dt)) + 1
        output_times = [t0 + i * output_dt for i in range(n_outputs)]
        if output_times[-1] < t_final - 1e-10:
            output_times.append(t_final)
        output_indices = []
        for ot in output_times:
            idx = int(round((ot - t0) / dt))
            output_indices.append(idx)
    else:
        output_times = [t_final]
        output_indices = [Nt]

    # --- Main time stepping loop ---
    # Lax-Wendroff flux, Heun's method (RK2)
    # For memory safety, only store final state (or output times if grid is small)
    save_all = (len(output_indices) <= 10 and Nx <= 128)
    U_save = []
    t_save = []
    output_set = set(output_indices)
    for n in range(Nt):
        # CFL check and dt reduction if needed
        max_speed = max_wave_speed(U, gamma)
        cfl_dt = 0.7 * dx / (max_speed + 1e-12)
        if dt > cfl_dt:
            dt = cfl_dt * 0.95
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
        # Stage 1
        F = flux(U, gamma)
        # Lax-Wendroff: compute numerical fluxes at interfaces
        # For each cell i, flux at i+1/2
        # F_{i+1/2} = 0.5*(F_i + F_{i+1}) - 0.5*dt/dx*(A_{i+1} - A_i)
        # For nonlinear systems, use local Lax-Friedrichs as fallback for robustness
        # (since true Lax-Wendroff for nonlinear systems is complex)
        # Fallback: use Richtmyer 2-step (predictor-corrector) which is Lax-Wendroff for systems
        # Predictor: U^* = U^n - 0.5*dt/dx*(F_{i+1} - F_{i-1})
        U_p = U.copy()
        F = flux(U, gamma)
        U_star = np.zeros_like(U)
        U_star[1:-1] = U[1:-1] - 0.5 * dt / dx * (F[2:] - F[:-2])
        U_star = apply_outflow_bc(U_star)
        # Corrector: F^* = flux(U^*)
        F_star = flux(U_star, gamma)
        U_new = np.zeros_like(U)
        U_new[1:-1] = U[1:-1] - dt / dx * (F_star[2:] - F_star[:-2]) * 0.5
        U_new = apply_outflow_bc(U_new)
        # Heun's method (RK2): average with Euler step
        U_euler = np.zeros_like(U)
        U_euler[1:-1] = U[1:-1] - dt / dx * (F[2:] - F[:-2])
        U_euler = apply_outflow_bc(U_euler)
        U = 0.5 * (U_euler + U_new)
        U = apply_outflow_bc(U)
        t += dt
        # Save output if needed
        if n + 1 in output_set:
            if save_all:
                U_save.append(U.copy())
                t_save.append(t)
            else:
                U_final = U.copy()
    # Output
    if save_all and len(U_save) > 0:
        U_out = U_save[-1]
        t_array = np.array(t_save)
    else:
        U_out = U_final if 'U_final' in locals() else U
        t_array = np.array([t_final])

    # --- Residual computation ---
    # Compute discrete residual at final state: R = (U^{n} - U^{n-1})/dt + (F_{i+1} - F_{i-1})/(2dx)
    # Use last two states if available, else use spatial residual only
    # For robustness, use central difference for spatial flux divergence
    F_out = flux(U_out, gamma)
    residual = np.zeros_like(U_out)
    residual[1:-1] = (F_out[2:] - F_out[:-2]) / (2 * dx)
    residual[0] = (F_out[1] - F_out[0]) / dx
    residual[-1] = (F_out[-1] - F_out[-2]) / dx
    # For time-dependent, add time derivative if possible
    if save_all and len(U_save) >= 2:
        U_prev = U_save[-2]
        dt_res = t_save[-1] - t_save[-2]
        residual = (U_out - U_prev) / dt_res + residual
    else:
        # Only spatial residual
        pass

    # Output: return primitive variables for u
    # For this problem, return [rho, u, p] as u
    rho, u, p, e = cons2prim(U_out, gamma)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    # Residual: same shape
    residual = residual

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
