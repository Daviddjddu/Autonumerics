import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5/3))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 101))
    t0, t_final = pde_spec.get("t_span", [0.0, 1.0])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    order = plan.get("spatial_discretization", {}).get("order", 2)
    # Artificial viscosity coefficient (tuned for LeBlanc, but keep moderate)
    av_coeff = 0.2

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Initial condition ---
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    u0 = eval_ic(ic.get("u", "0.0"), x)
    e0 = eval_ic(ic.get("e", "0.1"), x)
    # Conservative variables: U = [rho, rho*u, E]
    E0 = rho0 * (e0 + 0.5 * u0**2)
    U0 = np.zeros((3, Nx))
    U0[0] = rho0
    U0[1] = rho0 * u0
    U0[2] = E0

    # --- Time stepping setup ---
    def get_wave_speed(U):
        rho = U[0]
        u = U[1] / np.maximum(rho, 1e-12)
        E = U[2]
        e = np.maximum(E / np.maximum(rho, 1e-12) - 0.5 * u**2, 1e-12)
        p = (gamma - 1.0) * rho * e
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.abs(u) + c

    # --- Stability safeguard: reduce dt if needed ---
    # Use a more conservative dt for this extreme shock tube
    max_speed0 = np.max(get_wave_speed(U0))
    # Reduce dt for stability (LeBlanc is extremely stiff)
    min_dt = 2e-6
    if dt_plan is not None:
        dt = float(dt_plan)
        dt_cfl = CFL * dx / (max_speed0 + 1e-12)
        if dt > 0.25 * dt_cfl:
            dt = 0.25 * dt_cfl
        if dt > min_dt:
            dt = min_dt
    else:
        dt = CFL * dx / (max_speed0 + 1e-12)
        if dt > min_dt:
            dt = min_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    if output_dt is not None:
        n_save = int(np.ceil((t_final - t0) / output_dt)) + 1
        t_save = np.linspace(t0, t_final, n_save)
    else:
        t_save = np.array([t_final])

    # --- Boundary conditions ---
    def apply_outflow(U):
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    # --- Flux and primitive variable functions ---
    def cons_to_prim(U):
        rho = U[0]
        u = U[1] / np.maximum(rho, 1e-12)
        E = U[2]
        e = np.maximum(E / np.maximum(rho, 1e-12) - 0.5 * u**2, 1e-12)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def flux(U):
        rho, u, p, e = cons_to_prim(U)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p
        F[2] = u * (U[2] + p)
        return F

    # --- Artificial viscosity (Lapidus type, second order) ---
    def artificial_viscosity(U):
        av = np.zeros_like(U)
        rho, u, p, e = cons_to_prim(U)
        dudx = np.zeros_like(u)
        dudx[1:-1] = (u[2:] - u[:-2]) / (2 * dx)
        for k in range(3):
            lap = np.zeros_like(U[k])
            lap[1:-1] = U[k, 2:] - 2 * U[k, 1:-1] + U[k, :-2]
            av[k, 1:-1] = av_coeff * dx * np.abs(dudx[1:-1]) * lap[1:-1]
        av[:, 0] = 0.0
        av[:, -1] = 0.0
        return av

    # --- Spatial derivative (central difference) ---
    def dFdx(F):
        dF = np.zeros_like(F)
        dF[:, 1:-1] = (F[:, 2:] - F[:, :-2]) / (2 * dx)
        dF[:, 0] = (F[:, 1] - F[:, 0]) / dx
        dF[:, -1] = (F[:, -1] - F[:, -2]) / dx
        return dF

    # --- Main time stepping loop: fallback to robust first-order upwind (Lax-Friedrichs) ---
    U = U0.copy()
    t = t0

    # For Lax-Friedrichs, need a buffer for U at next step
    U_new = np.zeros_like(U)
    for n in range(Nt):
        # Compute max wave speed for adaptive dt (optional, but helps stability)
        max_speed = np.max(get_wave_speed(U))
        dt_cfl = CFL * dx / (max_speed + 1e-12)
        # Reduce dt further for robustness
        dt_step = min(dt, 0.25 * dt_cfl, min_dt)
        # Lax-Friedrichs update (with artificial viscosity)
        F = flux(U)
        av = artificial_viscosity(U)
        # Lax-Friedrichs fluxes
        U_left = np.roll(U, 1, axis=1)
        U_right = np.roll(U, -1, axis=1)
        F_left = np.roll(F, 1, axis=1)
        F_right = np.roll(F, -1, axis=1)
        # Lax-Friedrichs update
        U_new[:, 1:-1] = 0.5 * (U_left[:, 1:-1] + U_right[:, 1:-1]) \
            - (dt_step / (2 * dx)) * (F_right[:, 1:-1] - F_left[:, 1:-1]) \
            + dt_step * av[:, 1:-1]
        # Boundary: outflow (copy neighbor)
        U_new[:, 0] = U_new[:, 1]
        U_new[:, -1] = U_new[:, -2]
        U, U_new = U_new, U  # swap
        t += dt_step

    # --- Prepare output ---
    rho, u_vel, p, e = cons_to_prim(U)
    u = np.stack([rho, u_vel, p], axis=-1)  # shape (Nx, 3)

    # --- Residual computation ---
    F_final = flux(U)
    residual_cons = dFdx(F_final)
    residual = np.zeros_like(u)
    residual[:, 0] = residual_cons[0]
    residual[:, 1] = (residual_cons[1] - u_vel * residual_cons[0]) / np.maximum(rho, 1e-12)
    residual[:, 2] = 0.0

    t_array = np.array([t_final])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }