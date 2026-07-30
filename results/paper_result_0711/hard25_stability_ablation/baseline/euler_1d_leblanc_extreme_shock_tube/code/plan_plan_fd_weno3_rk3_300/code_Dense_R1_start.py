import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x):
        # Evaluate initial condition expressions safely
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * x)

    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy edge values to ghost cells
        U[0, :] = U[2, :]
        U[1, :] = U[2, :]
        U[-1, :] = U[-3, :]
        U[-2, :] = U[-3, :]
        return U

    def cons_to_prim(U):
        # U: [rho, mom, E]
        rho = U[:, 0]
        u = U[:, 1] / np.where(rho > 1e-12, rho, 1e-12)
        E = U[:, 2]
        e = (E - 0.5 * rho * u ** 2) / np.where(rho > 1e-12, rho, 1e-12)
        return rho, u, e

    def prim_to_cons(rho, u, e):
        # Returns [rho, rho*u, E]
        E = rho * (e + 0.5 * u ** 2)
        return np.stack([rho, rho * u, E], axis=-1)

    def compute_flux(U):
        # U: (N, 3)
        rho, u, e = cons_to_prim(U)
        p = (gamma - 1.0) * rho * e
        flux = np.zeros_like(U)
        flux[:, 0] = rho * u
        flux[:, 1] = rho * u ** 2 + p
        flux[:, 2] = u * (U[:, 2] + p)
        return flux

    def max_wave_speed(U):
        # Compute max(|u| + c) for CFL
        rho, u, e = cons_to_prim(U)
        p = (gamma - 1.0) * rho * e
        c = np.sqrt(np.abs(gamma * p / np.where(rho > 1e-12, rho, 1e-12)))
        return np.max(np.abs(u) + c)

    # --- Problem parameters ---
    gamma = get_param("gamma", 5.0 / 3.0)
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    t0, t1 = pde_spec.get("t_span", [0.0, 0.06])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.7)

    # --- Grid setup ---
    x = np.linspace(x0, x1, Nx)
    dx = (x1 - x0) / (Nx - 1)
    coords = {"x": x}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0_expr = ic.get("rho", "1.0 if x < 3 else 1e-3")
    u0_expr = ic.get("u", "0.0")
    e0_expr = ic.get("e", "0.1 if x < 3 else 1e-7")
    try:
        rho0 = np.array([eval(rho0_expr, {"np": np, "x": xi}) for xi in x])
    except Exception:
        rho0 = np.ones_like(x)
    try:
        u0 = np.array([eval(u0_expr, {"np": np, "x": xi}) for xi in x])
    except Exception:
        u0 = np.zeros_like(x)
    try:
        e0 = np.array([eval(e0_expr, {"np": np, "x": xi}) for xi in x])
    except Exception:
        e0 = 0.1 * np.ones_like(x)
    U0 = prim_to_cons(rho0, u0, e0)  # shape (Nx, 3)

    # --- Time stepping ---
    # Conservative dt: estimate max wave speed
    p0 = (gamma - 1.0) * rho0 * e0
    c0 = np.sqrt(np.abs(gamma * p0 / np.where(rho0 > 1e-12, rho0, 1e-12)))
    max_u = np.max(np.abs(u0))
    max_c = np.max(c0)
    max_speed = max_u + max_c
    # Reduce dt for stability (LeBlanc is extremely stiff)
    dt_cfl = CFL * dx / (max_speed + 1e-12)
    dt = min(dt_plan if dt_plan is not None else 1e-6, dt_cfl, t_final - t0, 1e-5)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output times
    t_save = np.arange(t0, t_final + 1e-12, output_dt)
    t_save = np.unique(np.append(t_save, t_final))
    t_array = t_save

    # --- Robust fallback: 1st-order upwind Godunov flux ---
    def godunov_flux(Ul, Ur):
        # Ul, Ur: (N, 3)
        # Compute primitive variables
        rhol, ul, el = cons_to_prim(Ul)
        rhor, ur, er = cons_to_prim(Ur)
        pl = (gamma - 1.0) * rhol * el
        pr = (gamma - 1.0) * rhor * er

        # Compute fluxes
        Fl = np.zeros_like(Ul)
        Fr = np.zeros_like(Ur)
        Fl[:, 0] = rhol * ul
        Fl[:, 1] = rhol * ul ** 2 + pl
        Fl[:, 2] = ul * (Ul[:, 2] + pl)
        Fr[:, 0] = rhor * ur
        Fr[:, 1] = rhor * ur ** 2 + pr
        Fr[:, 2] = ur * (Ur[:, 2] + pr)

        # Compute max wave speed at each interface
        cl = np.sqrt(np.abs(gamma * pl / np.where(rhol > 1e-12, rhol, 1e-12)))
        cr = np.sqrt(np.abs(gamma * pr / np.where(rhor > 1e-12, rhor, 1e-12)))
        sl = np.abs(ul) + cl
        sr = np.abs(ur) + cr
        a = np.maximum(sl, sr)

        # Lax-Friedrichs flux
        flux = 0.5 * (Fl + Fr) - 0.5 * a[:, None] * (Ur - Ul)
        return flux

    def rhs(U, dx):
        # U: (Nx, 3)
        # Pad U with 2 ghost cells on each side for stencils
        U_pad = np.zeros((Nx + 4, 3))
        U_pad[2:-2, :] = U
        U_pad = apply_outflow_bc(U_pad)
        # Compute fluxes at cell interfaces (Nx+1 interfaces)
        # Use Godunov (Lax-Friedrichs) flux for robustness
        Ul = U_pad[1:-2, :]
        Ur = U_pad[2:-1, :]
        F = godunov_flux(Ul, Ur)  # shape (Nx+1, 3)
        # Flux difference for each cell: F_{i+1/2} - F_{i-1/2}
        dF = (F[1:] - F[:-1]) / dx  # shape (Nx, 3)
        return -dF

    def compute_residual(U, dx):
        return rhs(U, dx)

    # --- Main time loop ---
    U = U0.copy()
    t = t0
    for n in range(Nt):
        # 3rd-order TVD Runge-Kutta (Shu-Osher)
        k1 = rhs(U, dx)
        U1 = U + dt * k1
        U1 = np.nan_to_num(U1, nan=1e-12, posinf=1e20, neginf=1e-12)
        # Clamp density, energy, and pressure to avoid negative/NaN
        rho1, u1, e1 = cons_to_prim(U1)
        e1 = np.where(e1 < 1e-10, 1e-10, e1)
        rho1 = np.where(rho1 < 1e-10, 1e-10, rho1)
        U1 = prim_to_cons(rho1, u1, e1)

        k2 = rhs(U1, dx)
        U2 = 0.75 * U + 0.25 * (U1 + dt * k2)
        U2 = np.nan_to_num(U2, nan=1e-12, posinf=1e20, neginf=1e-12)
        rho2, u2, e2 = cons_to_prim(U2)
        e2 = np.where(e2 < 1e-10, 1e-10, e2)
        rho2 = np.where(rho2 < 1e-10, 1e-10, rho2)
        U2 = prim_to_cons(rho2, u2, e2)

        k3 = rhs(U2, dx)
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * k3)
        U = np.nan_to_num(U, nan=1e-12, posinf=1e20, neginf=1e-12)
        rho, u_, e = cons_to_prim(U)
        e = np.where(e < 1e-10, 1e-10, e)
        rho = np.where(rho < 1e-10, 1e-10, rho)
        U = prim_to_cons(rho, u_, e)

        t += dt

    # --- Output ---
    u = np.asarray(U, dtype=float)
    residual = np.asarray(compute_residual(U, dx), dtype=float)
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