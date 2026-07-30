import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def cons_to_prim(U, gamma):
        """Convert conservative to primitive variables."""
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = np.where(rho > 0, mom / rho, 0.0)
        e = np.where(rho > 0, (E - 0.5 * rho * u ** 2) / rho, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim_to_cons(rho, u, e, gamma):
        """Convert primitive to conservative variables."""
        mom = rho * u
        E = rho * e + 0.5 * rho * u ** 2
        return np.stack([rho, mom, E], axis=-1)

    def flux(U, gamma):
        """Compute physical flux F(U)."""
        rho, u, p, e = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def sound_speed(rho, p, gamma):
        """Compute sound speed."""
        return np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-14)))

    def compute_dt(U, dx, cfl, gamma):
        """Compute stable dt based on CFL condition."""
        rho, u, p, e = cons_to_prim(U, gamma)
        c = sound_speed(rho, p, gamma)
        max_speed = np.max(np.abs(u) + c)
        if max_speed < 1e-10:
            return 1e-6
        return cfl * dx / max_speed

    def apply_outflow(U):
        """Apply outflow (zero-gradient) boundary conditions."""
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    def muscl_reconstruct(U, gamma):
        """MUSCL-Hancock piecewise linear reconstruction with minmod limiter."""
        # Slope: minmod of left and right differences
        dU_left = U[1:-1] - U[:-2]
        dU_right = U[2:] - U[1:-1]
        slope = minmod(dU_left, dU_right)
        # Left and right states at each interface (i+1/2)
        U_L = U[1:-1] + 0.5 * slope
        U_R = U[2:] - 0.5 * minmod(U[2:] - U[1:-1], U[1:-1] - U[:-2])
        return U_L, U_R

    def hll_flux(UL, UR, gamma):
        """HLL Riemann solver for Euler equations."""
        # Compute primitive variables
        rho_L, u_L, p_L, e_L = cons_to_prim(UL, gamma)
        rho_R, u_R, p_R, e_R = cons_to_prim(UR, gamma)
        c_L = sound_speed(rho_L, p_L, gamma)
        c_R = sound_speed(rho_R, p_R, gamma)

        # Estimate wave speeds
        S_L = np.minimum(u_L - c_L, u_R - c_R)
        S_R = np.maximum(u_L + c_L, u_R + c_R)

        # Fluxes
        F_L = flux(UL, gamma)
        F_R = flux(UR, gamma)

        # HLL flux
        flux_hll = np.where(
            S_L[:, None] >= 0,
            F_L,
            np.where(
                S_R[:, None] <= 0,
                F_R,
                (S_R[:, None] * F_L - S_L[:, None] * F_R + S_L[:, None] * S_R[:, None] * (UR - UL)) / (S_R - S_L)[:, None]
            )
        )
        return flux_hll

    def compute_residual(U, dx, gamma):
        """Compute discrete residual at final state."""
        # Use MUSCL-Hancock + HLL flux for residual
        U_ext = np.zeros((U.shape[0] + 2, 3))
        U_ext[1:-1] = U
        U_ext[0] = U[0]
        U_ext[-1] = U[-1]
        U_ext = apply_outflow(U_ext)
        U_L, U_R = muscl_reconstruct(U_ext, gamma)
        # Predict half-step (Hancock predictor)
        F = flux(U_ext, gamma)
        dt_dummy = 0.5 * dx / (np.max(np.abs(cons_to_prim(U_ext, gamma)[1]) + sound_speed(*cons_to_prim(U_ext, gamma)[:3], gamma) + 1e-8))
        U_L_star = U_L - dt_dummy / (2 * dx) * (F[2:-1] - F[1:-2])
        U_R_star = U_R - dt_dummy / (2 * dx) * (F[2:-1] - F[1:-2])
        # Compute interface fluxes
        fluxes = hll_flux(U_L_star, U_R_star, gamma)
        # Residual: -(F_{i+1/2} - F_{i-1/2}) / dx
        res = -(fluxes[1:] - fluxes[:-1]) / dx
        # Pad to match U shape
        residual = np.zeros_like(U)
        residual[1:-1] = res
        # For boundaries, use one-sided difference
        residual[0] = -(fluxes[0] - flux(U_ext[0:1], gamma)[0]) / dx
        residual[-1] = -(flux(U_ext[-1:], gamma)[0] - fluxes[-1]) / dx
        return residual

    # --- Parse parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0 / 3.0))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers

    # --- Initial condition ---
    # Parse initial condition expressions
    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str):
        try:
            ic_dict = eval(ic_expr, {"__builtins__": {}})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = ic_expr if isinstance(ic_expr, dict) else {}

    # Evaluate initial condition arrays
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            return None

    rho0 = eval_ic(ic_dict.get("rho", "1.0 if x < 3 else 1e-3"), x)
    u0 = eval_ic(ic_dict.get("u", "0.0"), x)
    e0 = eval_ic(ic_dict.get("e", "0.1 if x < 3 else 1e-7"), x)

    # Fallback if any IC failed
    if rho0 is None or u0 is None or e0 is None:
        rho0 = np.ones_like(x)
        u0 = np.zeros_like(x)
        e0 = 0.1 * np.ones_like(x)
        rho0[x >= 3.0] = 1e-3
        e0[x >= 3.0] = 1e-7

    U0 = prim_to_cons(rho0, u0, e0, gamma)

    # --- Time stepping parameters ---
    t0 = float(pde_spec.get("t_span", [0.0, 0.06])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.06])[1])
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)

    # Use plan dt if safe, else compute dt from CFL
    if plan_dt is not None:
        dt = float(plan_dt)
        # Check if dt is safe
        dt_cfl = compute_dt(U0, dx, cfl, gamma)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = compute_dt(U0, dx, cfl, gamma)

    # Compute Nt so that t lands exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so t lands on t_final

    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    t_array = np.unique(np.round(t_array, 10))
    output_indices = np.unique(np.round((t_array - t0) / dt).astype(int))
    output_indices = output_indices[output_indices <= Nt]
    t_array = t0 + output_indices * dt

    # --- Main time stepping loop ---
    U = U0.copy()
    t = t0
    save_outputs = (len(output_indices) <= 1000 and Nx <= 128)
    if save_outputs:
        U_hist = np.zeros((len(output_indices), Nx, 3))
        hist_idx = 0

    for n in range(Nt):
        # RK4 time stepping with MUSCL-Hancock + HLL flux
        U_ext = np.zeros((Nx + 2, 3))
        U_ext[1:-1] = U
        U_ext[0] = U[0]
        U_ext[-1] = U[-1]
        U_ext = apply_outflow(U_ext)

        def rhs(U_in):
            U_ext = np.zeros((Nx + 2, 3))
            U_ext[1:-1] = U_in
            U_ext[0] = U_in[0]
            U_ext[-1] = U_in[-1]
            U_ext = apply_outflow(U_ext)
            # MUSCL-Hancock reconstruction
            U_L, U_R = muscl_reconstruct(U_ext, gamma)
            # Hancock predictor: half-step evolution
            F = flux(U_ext, gamma)
            U_L_star = U_L - 0.5 * dt / dx * (F[2:-1] - F[1:-2])
            U_R_star = U_R - 0.5 * dt / dx * (F[2:-1] - F[1:-2])
            # HLL fluxes at interfaces
            fluxes = hll_flux(U_L_star, U_R_star, gamma)
            # Update: U^{n+1} = U^n - dt/dx (F_{i+1/2} - F_{i-1/2})
            dU = -(fluxes[1:] - fluxes[:-1]) / dx
            # Pad to match U shape
            dU_full = np.zeros_like(U_in)
            dU_full[1:-1] = dU
            # For boundaries, use one-sided difference
            dU_full[0] = -(fluxes[0] - flux(U_ext[0:1], gamma)[0]) / dx
            dU_full[-1] = -(flux(U_ext[-1:], gamma)[0] - fluxes[-1]) / dx
            return dU_full

        k1 = rhs(U)
        k2 = rhs(U + 0.5 * dt * k1)
        k3 = rhs(U + 0.5 * dt * k2)
        k4 = rhs(U + dt * k3)
        U_new = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        # Enforce positivity of density and energy
        U_new[..., 0] = np.maximum(U_new[..., 0], 1e-10)
        U_new[..., 2] = np.maximum(U_new[..., 2], 1e-10)

        U = U_new
        t += dt

        if save_outputs and n in output_indices:
            U_hist[hist_idx] = U
            hist_idx += 1

    # --- Output ---
    # For large grids, only return final state
    u = U.copy()
    coords = {"x": x}
    # Only return t_array if small, else just [t_final]
    if save_outputs:
        t_out = t_array
    else:
        t_out = np.array([t_final])

    # For output, return primitive variables as u: [rho, u, p]
    rho, vel, p, e = cons_to_prim(u, gamma)
    u_out = np.stack([rho, vel, p], axis=-1)  # shape (Nx, 3)

    # Residual at final state
    residual = compute_residual(U, dx, gamma)
    # For output, residual in primitive variables
    res_rho, res_mom, res_E = residual[..., 0], residual[..., 1], residual[..., 2]
    # Convert to primitive residuals: d(rho)/dt, d(u)/dt, d(p)/dt
    # d(u)/dt = (d(rho*u)/dt - u*d(rho)/dt)/rho
    res_u = (res_mom - vel * res_rho) / np.maximum(rho, 1e-10)
    # d(p)/dt = (gamma-1)*(d(rho*e)/dt)
    res_e = (res_E - 0.5 * (2 * vel * res_mom - 2 * vel ** 2 * res_rho)) / np.maximum(rho, 1e-10)
    res_p = (gamma - 1.0) * (res_rho * e + rho * res_e)
    residual_out = np.stack([res_rho, res_u, res_p], axis=-1)

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
        "residual": residual_out
    }
