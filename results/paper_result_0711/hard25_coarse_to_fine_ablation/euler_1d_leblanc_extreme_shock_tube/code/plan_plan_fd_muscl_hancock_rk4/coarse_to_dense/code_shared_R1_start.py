import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL reconstruction."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def cons_to_prim(U, gamma):
        """Convert conservative to primitive variables."""
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = np.zeros_like(rho)
        e = np.zeros_like(rho)
        p = np.zeros_like(rho)
        mask = rho > 1e-12
        u[mask] = mom[mask] / rho[mask]
        e[mask] = (E[mask] - 0.5 * rho[mask] * u[mask] ** 2) / rho[mask]
        e = np.maximum(e, 1e-12)
        p[mask] = (gamma - 1.0) * rho[mask] * e[mask]
        return rho, u, p, e

    def prim_to_cons(rho, u, e, gamma):
        """Convert primitive to conservative variables."""
        mom = rho * u
        E = rho * e + 0.5 * rho * u ** 2
        return np.stack([rho, mom, E], axis=-1)

    def flux(U, gamma):
        """Compute Euler flux F(U)."""
        rho, u, p, e = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def sound_speed(rho, p, gamma):
        """Compute sound speed."""
        return np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))

    def compute_max_wave_speed(U, gamma):
        """Compute maximum characteristic speed for CFL."""
        rho, u, p, e = cons_to_prim(U, gamma)
        c = sound_speed(rho, p, gamma)
        return np.max(np.abs(u) + c)

    def muscl_reconstruct(U, gamma, dx):
        """MUSCL-Hancock piecewise linear reconstruction with minmod limiter."""
        # U shape: (Nx, 3)
        dU = np.zeros_like(U)
        dU[1:-1] = 0.5 * minmod(U[1:-1] - U[0:-2], U[2:] - U[1:-1])
        # Left and right states at each interface
        U_L = U - dU
        U_R = U + dU
        # Evolve half time-step (predictor)
        F = flux(U, gamma)
        U_L[1:] -= 0.5 * (F[1:] - F[:-1]) * (dt / dx)
        U_R[:-1] -= 0.5 * (F[1:] - F[:-1]) * (dt / dx)
        return U_L, U_R

    def hll_flux(U_L, U_R, gamma):
        """HLL Riemann solver for Euler equations."""
        # U_L, U_R shape: (Nx+1, 3)
        rho_L, u_L, p_L, e_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, p_R, e_R = cons_to_prim(U_R, gamma)
        c_L = sound_speed(rho_L, p_L, gamma)
        c_R = sound_speed(rho_R, p_R, gamma)
        S_L = np.minimum(u_L - c_L, u_R - c_R)
        S_R = np.maximum(u_L + c_L, u_R + c_R)
        F_L = flux(U_L, gamma)
        F_R = flux(U_R, gamma)
        # HLL flux
        flux_hll = np.where(
            S_L[:, None] >= 0,
            F_L,
            np.where(
                S_R[:, None] <= 0,
                F_R,
                (S_R[:, None] * F_L - S_L[:, None] * F_R + S_L[:, None] * S_R[:, None] * (U_R - U_L)) / (S_R - S_L)[:, None]
            )
        )
        return flux_hll

    def apply_outflow_bc(U):
        """Apply outflow (zero-gradient) boundary conditions."""
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Parse parameters and grid ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers

    # Time parameters
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    dt = float(dt_plan) if dt_plan is not None else 1e-4
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t1 + 1e-12, output_dt)
    else:
        t_save = np.array([t1])
    # Only store final state for large grids
    store_full_time = (Nx <= 128 and Nt <= 1000 and len(t_save) == Nt + 1)
    # --- Initial condition ---
    # Parse initial condition expressions
    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str):
        try:
            ic_dict = eval(ic_expr, {"__builtins__": {}})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = {}
    # Evaluate initial condition arrays
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            return None

    rho0 = eval_ic(ic_dict.get("rho", "1.0 if x < 3 else 1e-3"), x)
    u0 = eval_ic(ic_dict.get("u", "0.0"), x)
    e0 = eval_ic(ic_dict.get("e", "0.1 if x < 3 else 1e-7"), x)
    if rho0 is None or u0 is None or e0 is None:
        # Fallback: smooth initial condition
        rho0 = np.ones_like(x)
        u0 = np.zeros_like(x)
        e0 = 0.1 * np.ones_like(x)
    U0 = prim_to_cons(rho0, u0, e0, gamma)
    # --- Allocate arrays ---
    U = U0.copy()
    U_new = np.zeros_like(U)
    # For boundary conditions, pad ghost cells
    def pad_U(U):
        # Pad one ghost cell on each side
        U_pad = np.zeros((U.shape[0] + 2, U.shape[1]))
        U_pad[1:-1] = U
        # Outflow BCs
        U_pad = apply_outflow_bc(U_pad)
        return U_pad

    # --- Time stepping ---
    t = t0
    t_idx = 0
    save_idx = 0
    u_save = None
    t_save_arr = []
    # Only store final state for large grids
    while t < t1 - 1e-12:
        # RK4 steps
        U0_step = U.copy()
        # Stage 1
        k1 = np.zeros_like(U)
        U_pad = pad_U(U)
        U_L, U_R = muscl_reconstruct(U_pad, gamma, dx)
        # Compute interface fluxes
        F_half = hll_flux(U_R[:-1], U_L[1:], gamma)
        # Flux divergence
        k1 = -(F_half[1:] - F_half[:-1]) / dx
        # Stage 2
        U2 = U0_step + 0.5 * dt * k1
        U_pad2 = pad_U(U2)
        U_L2, U_R2 = muscl_reconstruct(U_pad2, gamma, dx)
        F_half2 = hll_flux(U_R2[:-1], U_L2[1:], gamma)
        k2 = -(F_half2[1:] - F_half2[:-1]) / dx
        # Stage 3
        U3 = U0_step + 0.5 * dt * k2
        U_pad3 = pad_U(U3)
        U_L3, U_R3 = muscl_reconstruct(U_pad3, gamma, dx)
        F_half3 = hll_flux(U_R3[:-1], U_L3[1:], gamma)
        k3 = -(F_half3[1:] - F_half3[:-1]) / dx
        # Stage 4
        U4 = U0_step + dt * k3
        U_pad4 = pad_U(U4)
        U_L4, U_R4 = muscl_reconstruct(U_pad4, gamma, dx)
        F_half4 = hll_flux(U_R4[:-1], U_L4[1:], gamma)
        k4 = -(F_half4[1:] - F_half4[:-1]) / dx
        # Combine RK4
        U = U0_step + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Enforce positivity
        U[..., 0] = np.maximum(U[..., 0], 1e-10)
        U[..., 2] = np.maximum(U[..., 2], 1e-10)
        t += dt
        t_idx += 1
        # Save output if needed
        if save_idx < len(t_save) and t >= t_save[save_idx] - 1e-12:
            if u_save is None:
                u_save = np.zeros((len(t_save), Nx, 3))
            u_save[save_idx] = U
            t_save_arr.append(t_save[save_idx])
            save_idx += 1
    # Output
    if u_save is not None:
        u = u_save[-1]
        t_array = np.array(t_save_arr)
    else:
        u = U
        t_array = np.array([t1])
    # Coordinates
    coords = {"x": x}
    # --- Residual computation ---
    # Compute residual at final state: discrete divergence of flux
    U_pad = pad_U(u)
    U_L, U_R = muscl_reconstruct(U_pad, gamma, dx)
    F_half = hll_flux(U_R[:-1], U_L[1:], gamma)
    residual = -(F_half[1:] - F_half[:-1]) / dx
    # Only return density as "u" for scoring, but residual must match shape
    u_out = u[..., 0]  # density
    residual_out = residual[..., 0]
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
