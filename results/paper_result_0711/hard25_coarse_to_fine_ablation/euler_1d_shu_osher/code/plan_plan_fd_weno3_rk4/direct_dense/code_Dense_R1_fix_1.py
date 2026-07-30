import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec["domain"].get("x_min", -5.0), pde_spec["domain"].get("x_max", 5.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 450)
    if Nx is None:
        Nx = 450
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Time parameters ---
    t0, t1 = 0.0, 1.8
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)

    # --- Initial condition ---
    def initial_condition(x):
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, x.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    U = initial_condition(x)  # shape (3, Nx)

    # --- Helper functions for Euler fluxes ---
    def cons_to_prim(U):
        rho = U[0]
        u = U[1] / (rho + 1e-12)
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        # Avoid negative pressure
        p = np.maximum(p, 1e-8)
        return rho, u, p

    def prim_to_cons(rho, u, p):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, rho.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    def flux(U):
        rho, u, p = cons_to_prim(U)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U):
        rho, u, p = cons_to_prim(U)
        c = np.sqrt(np.abs(gamma * p / (rho + 1e-12)))
        return np.max(np.abs(u) + c)

    # --- Robust fallback: TVD Lax-Friedrichs (Rusanov) flux, first-order in time and space ---
    # This is more robust than WENO3+RK4 for large shocks and entropy waves
    def compute_rhs(U):
        # Outflow BC: copy boundary values from adjacent cells
        U_bc = U.copy()
        U_bc[:, 0] = U_bc[:, 1]
        U_bc[:, -1] = U_bc[:, -2]
        F = flux(U_bc)
        # Compute max local wave speed at each interface
        rho, u, p = cons_to_prim(U_bc)
        c = np.sqrt(np.abs(gamma * p / (rho + 1e-12)))
        a = np.abs(u) + c
        a_face = np.maximum(a[:-1], a[1:])  # shape (Nx-1,)
        # Compute numerical flux at interfaces
        F_face = 0.5 * (F[:, :-1] + F[:, 1:]) - 0.5 * a_face * (U_bc[:, 1:] - U_bc[:, :-1])
        rhs = np.zeros_like(U)
        rhs[:, 1:-1] = -(F_face[:, 1:] - F_face[:, :-1]) / dx
        # Outflow BC: zero gradient
        rhs[:, 0] = 0.0
        rhs[:, -1] = 0.0
        return rhs

    # --- Time stepping: RK4 with robust CFL check ---
    # Estimate initial max wave speed
    max_speed0 = max_wave_speed(U)
    dt_cfl = CFL * dx / (max_speed0 + 1e-8)
    dt = dt_plan if dt_plan is not None else dt_cfl
    # For robustness, reduce dt if necessary
    if dt > 0.5 * dt_cfl:
        dt = 0.5 * dt_cfl
    # If still too large, reduce further
    dt = min(dt, 0.5 * dx / (max_speed0 + 1e-8), 0.0005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    t = t0
    U_curr = U.copy()
    for n in range(Nt):
        def apply_outflow(U):
            U[:, 0] = U[:, 1]
            U[:, -1] = U[:, -2]
            return U

        # RK4 steps with robust flux
        k1 = compute_rhs(U_curr)
        U1 = apply_outflow(U_curr + 0.5 * dt * k1)
        k2 = compute_rhs(U1)
        U2 = apply_outflow(U_curr + 0.5 * dt * k2)
        k3 = compute_rhs(U2)
        U3 = apply_outflow(U_curr + dt * k3)
        k4 = compute_rhs(U3)
        U_next = U_curr + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Enforce positivity and outflow BC
        U_next = apply_outflow(U_next)
        # Avoid negative density/energy
        U_next[0] = np.maximum(U_next[0], 1e-8)
        U_next[2] = np.maximum(U_next[2], 1e-8)
        U_curr = U_next
        t += dt

    U_final = U_curr.copy()
    # Output: primitive variables for scoring
    rho, u, p = cons_to_prim(U_final)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)

    # Residual: discrete PDE residual at final state
    # Use the same robust flux as above
    F = flux(U_final)
    rho, u, p = cons_to_prim(U_final)
    c = np.sqrt(np.abs(gamma * p / (rho + 1e-12)))
    a = np.abs(u) + c
    a_face = np.maximum(a[:-1], a[1:])
    F_face = 0.5 * (F[:, :-1] + F[:, 1:]) - 0.5 * a_face * (U_final[:, 1:] - U_final[:, :-1])
    resU = np.zeros_like(U_final)
    resU[:, 1:-1] = -(F_face[:, 1:] - F_face[:, :-1]) / dx
    # Map to primitive residuals (approximate, for scoring)
    residual = np.zeros_like(u_out)
    residual[:, 0] = resU[0]
    residual[:, 1] = resU[1] / (U_final[0] + 1e-12)
    residual[:, 2] = (gamma - 1) * (resU[2] - 0.5 * resU[0] * (u ** 2))

    # Sanitize output
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }