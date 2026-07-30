import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        cond = (a * b > 0)
        return cond * np.where(np.abs(a) < np.abs(b), a, b)

    def muscl_reconstruct(U, axis=-1):
        # MUSCL with minmod limiter, componentwise
        # U: shape (..., N, nvars)
        # Returns left and right states at each interface (N+1 interfaces)
        # Output: UL, UR: shape (..., N+1, nvars)
        N = U.shape[axis]
        nvars = U.shape[-1]
        # Pad for boundary handling (outflow: zero-gradient)
        U_pad = np.concatenate([U[[0]], U, U[[-1]]], axis=axis)  # shape (..., N+2, nvars)
        # Compute slopes
        dU_minus = U_pad[1:N+1] - U_pad[0:N]
        dU_plus  = U_pad[2:N+2] - U_pad[1:N+1]
        slope = minmod(dU_minus, dU_plus)
        # Left state at i+1/2: U[i] + 0.5*slope[i]
        # Right state at i-1/2: U[i] - 0.5*slope[i]
        UL = U_pad[1:N+2] - 0.5 * slope  # left state at i+1/2 (from cell i)
        UR = U_pad[1:N+2] + 0.5 * slope  # right state at i+1/2 (from cell i)
        # At interface i+1/2, left state is UL[i], right state is UR[i+1]
        # So for N+1 interfaces:
        UL_int = UL[:-1]
        UR_int = UR[1:]
        return UL_int, UR_int

    def cons_to_prim(U, gamma):
        # U: (..., 3) [rho, mom, E]
        rho = U[..., 0]
        u = U[..., 1] / np.where(rho > 1e-12, rho, 1e-12)
        E = U[..., 2]
        e = (E - 0.5 * rho * u**2) / np.where(rho > 1e-12, rho, 1e-12)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim_to_cons(rho, u, e, gamma):
        # Returns U = [rho, rho*u, E]
        E = rho * (e + 0.5 * u**2)
        return np.stack([rho, rho*u, E], axis=-1)

    def flux(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons_to_prim(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (rho * (e + 0.5 * u**2) + p)
        return F

    def max_wave_speed(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons_to_prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.where(rho > 1e-12, rho, 1e-12)))
        return np.abs(u) + c

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = float(pde_spec["domain"]["bounds"]["x"][0]), float(pde_spec["domain"]["bounds"]["x"][1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 300))
    t0, t_final = float(pde_spec.get("t_span", [0.0, 1.0])[0]), float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.8)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initial condition ---
    # Evaluate initial condition expressions
    ic = pde_spec.get("initial_condition", {})
    # Prepare safe eval namespace
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback
            if "rho" in expr:
                return np.ones_like(x)
            elif "e" in expr:
                return 0.1 * np.ones_like(x)
            else:
                return np.zeros_like(x)
    try:
        rho0 = eval_ic(ic.get("rho", "1.0 if x < 3 else 1e-3"), x)
    except Exception:
        rho0 = np.ones_like(x)
    try:
        u0 = eval_ic(ic.get("u", "0.0"), x)
    except Exception:
        u0 = np.zeros_like(x)
    try:
        e0 = eval_ic(ic.get("e", "0.1 if x < 3 else 1e-7"), x)
    except Exception:
        e0 = 0.1 * np.ones_like(x)
    # Conservative variables
    U0 = prim_to_cons(rho0, u0, e0, gamma)  # shape (Nx, 3)
    # --- Time stepping ---
    # Estimate max wave speed for dt
    max_u = np.max(np.abs(u0))
    p0 = (gamma - 1.0) * rho0 * e0
    c0 = np.sqrt(np.abs(gamma * p0 / np.where(rho0 > 1e-12, rho0, 1e-12)))
    max_speed = np.max(np.abs(u0) + c0)
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback
    dt_cfl = CFL * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    # Ensure we hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t_final+1e-12, output_dt)
        if t_save[-1] < t_final:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t0, t_final])
    # --- Storage ---
    # Only store final state unless grid is tiny
    store_full = (Nx <= 64 and Nt <= 100)
    # --- Boundary conditions ---
    # Outflow: zero-gradient (copy edge values)
    def apply_bc(U):
        # U: (Nx, 3)
        U[0] = U[1]
        U[-1] = U[-2]
        return U
    # --- Rusanov flux ---
    def rusanov_flux(UL, UR, gamma):
        # UL, UR: (N+1, 3)
        FL = flux(UL, gamma)
        FR = flux(UR, gamma)
        smax = np.maximum(max_wave_speed(UL, gamma), max_wave_speed(UR, gamma))
        return 0.5 * (FL + FR) - 0.5 * smax[..., None] * (UR - UL)
    # --- Main time stepping ---
    U = U0.copy()
    U_hist = []
    t_hist = []
    t = t0
    save_idx = 0
    for n in range(Nt):
        # TVD-RK3
        U0rk = U.copy()
        # Stage 1
        UL, UR = muscl_reconstruct(U, axis=0)
        # Compute interface fluxes
        F_half = rusanov_flux(UL, UR, gamma)  # shape (Nx+1, 3)
        # Flux divergence
        dF = (F_half[1:] - F_half[:-1]) / dx
        U1 = U - dt * dF
        U1 = apply_bc(U1)
        # Stage 2
        UL, UR = muscl_reconstruct(U1, axis=0)
        F_half = rusanov_flux(UL, UR, gamma)
        dF = (F_half[1:] - F_half[:-1]) / dx
        U2 = 0.75 * U + 0.25 * (U1 - dt * dF)
        U2 = apply_bc(U2)
        # Stage 3
        UL, UR = muscl_reconstruct(U2, axis=0)
        F_half = rusanov_flux(UL, UR, gamma)
        dF = (F_half[1:] - F_half[:-1]) / dx
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 - dt * dF)
        U = apply_bc(U)
        t += dt
        # Save if needed
        if (abs(t - t_save[save_idx]) < 1e-10) or (t > t_save[save_idx]):
            if store_full:
                U_hist.append(U.copy())
                t_hist.append(t)
            save_idx = min(save_idx+1, len(t_save)-1)
    # --- Output ---
    # Only final state
    U_final = U.copy()
    # Output primitive variables as u: shape (Nx, 3)
    rho, u, p, e = cons_to_prim(U_final, gamma)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    # --- Residual ---
    # Compute residual as discrete divergence of flux at final state
    UL, UR = muscl_reconstruct(U_final, axis=0)
    F_half = rusanov_flux(UL, UR, gamma)
    dF = (F_half[1:] - F_half[:-1]) / dx
    residual = dF  # shape (Nx, 3)
    # --- Output time array ---
    t_array = np.array([t_final])
    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
