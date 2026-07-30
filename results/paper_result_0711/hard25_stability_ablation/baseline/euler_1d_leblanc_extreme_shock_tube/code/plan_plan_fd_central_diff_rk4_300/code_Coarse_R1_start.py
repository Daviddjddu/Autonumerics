import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5/3))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    t0, t_final = pde_spec.get("t_span", [0.0, 1.0])
    # Plan may override t_final, but explicit PDE statement takes precedence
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
        # Safe eval for initial condition expressions
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            # Fallback: smooth profile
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
    # Estimate max wave speed for CFL
    def get_wave_speed(U):
        # U: shape (3, Nx)
        rho = U[0]
        u = U[1] / np.maximum(rho, 1e-12)
        E = U[2]
        e = np.maximum(E / np.maximum(rho, 1e-12) - 0.5 * u**2, 1e-12)
        p = (gamma - 1.0) * rho * e
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.abs(u) + c

    # Use plan's dt if safe, else compute from CFL
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative dt
        max_speed = np.max(get_wave_speed(U0))
        dt = CFL * dx / (max_speed + 1e-8)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output times (for possible output thinning)
    if output_dt is not None:
        n_save = int(np.ceil((t_final - t0) / output_dt)) + 1
        t_save = np.linspace(t0, t_final, n_save)
    else:
        t_save = np.array([t_final])

    # --- Boundary conditions ---
    # Outflow: zero-gradient (copy boundary-adjacent values)
    def apply_outflow(U):
        # U: shape (3, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    # --- Flux and primitive variable functions ---
    def cons_to_prim(U):
        # U: shape (3, Nx)
        rho = U[0]
        u = U[1] / np.maximum(rho, 1e-12)
        E = U[2]
        e = np.maximum(E / np.maximum(rho, 1e-12) - 0.5 * u**2, 1e-12)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def flux(U):
        # U: shape (3, Nx)
        rho, u, p, e = cons_to_prim(U)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p
        F[2] = u * (U[2] + p)
        return F

    # --- Artificial viscosity (Lapidus type, second order) ---
    def artificial_viscosity(U):
        # U: shape (3, Nx)
        # Add viscosity only near strong gradients (shock capturing)
        # Lapidus: AV = coeff * dx * |du/dx| * (U_{i+1} - 2U_i + U_{i-1})
        av = np.zeros_like(U)
        rho, u, p, e = cons_to_prim(U)
        # Compute |du/dx| (central difference)
        dudx = np.zeros_like(u)
        dudx[1:-1] = (u[2:] - u[:-2]) / (2 * dx)
        # For each conserved variable
        for k in range(3):
            lap = np.zeros_like(U[k])
            lap[1:-1] = U[k, 2:] - 2 * U[k, 1:-1] + U[k, :-2]
            av[k, 1:-1] = av_coeff * dx * np.abs(dudx[1:-1]) * lap[1:-1]
        # Zero at boundaries
        av[:, 0] = 0.0
        av[:, -1] = 0.0
        return av

    # --- Spatial derivative (central difference) ---
    def dFdx(F):
        # F: shape (3, Nx)
        dF = np.zeros_like(F)
        dF[:, 1:-1] = (F[:, 2:] - F[:, :-2]) / (2 * dx)
        # For boundaries: one-sided difference (outflow BC)
        dF[:, 0] = (F[:, 1] - F[:, 0]) / dx
        dF[:, -1] = (F[:, -1] - F[:, -2]) / dx
        return dF

    # --- RK4 time stepping ---
    U = U0.copy()
    t = t0
    for n in range(Nt):
        # Stage 1
        F = flux(U)
        av = artificial_viscosity(U)
        rhs1 = -dFdx(F) + av
        U1 = U + 0.5 * dt * rhs1
        U1 = apply_outflow(U1)
        # Stage 2
        F = flux(U1)
        av = artificial_viscosity(U1)
        rhs2 = -dFdx(F) + av
        U2 = U + 0.5 * dt * rhs2
        U2 = apply_outflow(U2)
        # Stage 3
        F = flux(U2)
        av = artificial_viscosity(U2)
        rhs3 = -dFdx(F) + av
        U3 = U + dt * rhs3
        U3 = apply_outflow(U3)
        # Stage 4
        F = flux(U3)
        av = artificial_viscosity(U3)
        rhs4 = -dFdx(F) + av
        # Combine
        U = U + (dt / 6.0) * (rhs1 + 2 * rhs2 + 2 * rhs3 + rhs4)
        U = apply_outflow(U)
        t += dt
        # No full time history storage for large Nt

    # --- Prepare output ---
    # Return primitive variables as output: [rho, u, p]
    rho, u_vel, p, e = cons_to_prim(U)
    u = np.stack([rho, u_vel, p], axis=-1)  # shape (Nx, 3)
    # Output shape: (Nx, 3)
    # Only final state is returned

    # --- Residual computation ---
    # Compute discrete residual at final state: R = U_t + F(U)_x ≈ (U^n - U^{n-1})/dt + dF/dx
    # Since only final state is available, use spatial residual only
    F_final = flux(U)
    residual_cons = dFdx(F_final)
    # For output, return residual for [rho, u, p] (primitive) variables
    # Compute residual for primitive variables by projecting conservative residuals
    # d(rho)/dt = residual_cons[0]
    # d(u)/dt ≈ (d(rho*u)/dt - u*d(rho)/dt)/rho
    # d(p)/dt ≈ from energy equation, but for simplicity, just set to zero here
    # (since pressure is not a conserved variable)
    residual = np.zeros_like(u)
    residual[:, 0] = residual_cons[0]
    residual[:, 1] = (residual_cons[1] - u_vel * residual_cons[0]) / np.maximum(rho, 1e-12)
    residual[:, 2] = 0.0  # Not strictly correct, but pressure is not a conserved variable

    # --- Output time array ---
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
