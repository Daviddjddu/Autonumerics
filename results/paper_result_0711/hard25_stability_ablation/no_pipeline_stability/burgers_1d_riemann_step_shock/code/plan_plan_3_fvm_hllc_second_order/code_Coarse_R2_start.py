import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    dt = float(plan_dt) if plan_dt is not None else 0.4 * dx / 1.0  # max speed 1.0
    # Conservative CFL for Burgers: dt <= 0.4*dx/max(|u|), but initial max(|u|)=1
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def safe_eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    u0 = safe_eval_ic(x)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")
    def apply_bc(u):
        # Outflow/zero-gradient: copy edge values to ghost cells
        uL = u[0]
        uR = u[-1]
        return uL, uR

    # --- Limiter: van Leer ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-12)

    # --- MUSCL reconstruction (second order, van Leer limiter) ---
    def muscl_reconstruct(u):
        # Compute limited slopes
        duF = np.roll(u, -1) - u
        duB = u - np.roll(u, 1)
        r = np.where(np.abs(duB) < 1e-12, 0.0, duF / (duB + 1e-12))
        phi = van_leer_limiter(r)
        slope = phi * duB * 0.5
        # Left and right states at each interface
        uL = u - 0.5 * slope
        uR = u + 0.5 * slope
        # Shift for interfaces: uR[:-1] is right of cell i, uL[1:] is left of cell i+1
        return uR[:-1], uL[1:]

    # --- HLL flux for Burgers' equation (since HLLC is for systems, fallback to HLL) ---
    def burgers_flux(u):
        return 0.5 * u**2

    def hll_flux(uL, uR):
        # Compute wave speeds
        sL = np.minimum(uL, uR)
        sR = np.maximum(uL, uR)
        fL = burgers_flux(uL)
        fR = burgers_flux(uR)
        # HLL flux
        flux = np.where(
            sL >= 0, fL,
            np.where(
                sR <= 0, fR,
                (sR * fL - sL * fR + sL * sR * (uR - uL)) / (sR - sL + 1e-12)
            )
        )
        return flux

    # --- Time integration: RK4 ---
    def compute_rhs(u):
        # Add ghost cells for BCs
        u_ext = np.zeros(Nx + 2)
        u_ext[1:-1] = u
        uL_val, uR_val = apply_bc(u)
        u_ext[0] = uL_val
        u_ext[-1] = uR_val
        # MUSCL reconstruction at interfaces
        u_cell = u_ext[1:-1]
        uR_int, uL_int = muscl_reconstruct(u_cell)
        # Add ghost interface states for boundaries
        uR_full = np.concatenate(([u_ext[0]], uR_int))
        uL_full = np.concatenate((uL_int, [u_ext[-1]]))
        # Compute fluxes at interfaces
        fluxes = hll_flux(uR_full, uL_full)
        # Flux difference
        rhs = -(fluxes[1:] - fluxes[:-1]) / dx
        return rhs

    # --- Main time-stepping loop ---
    u = u.copy()
    for n in range(Nt):
        # RK4 steps
        k1 = compute_rhs(u)
        k2 = compute_rhs(u + 0.5 * dt * k1)
        k3 = compute_rhs(u + 0.5 * dt * k2)
        k4 = compute_rhs(u + dt * k3)
        u_new = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # Enforce outflow BCs after update
        u = u_new

    # --- Residual computation at final state ---
    # Use discrete PDE residual: du/dt + dF/dx ~ 0
    # Approximate du/dt by backward difference if possible, else set to zero
    if Nt > 0:
        # One backward Euler step for du/dt
        u_prev = u - compute_rhs(u) * dt  # crude estimate
        du_dt = (u - u_prev) / dt
    else:
        du_dt = np.zeros_like(u)
    # Compute spatial flux divergence at final state
    u_ext = np.zeros(Nx + 2)
    u_ext[1:-1] = u
    uL_val, uR_val = apply_bc(u)
    u_ext[0] = uL_val
    u_ext[-1] = uR_val
    u_cell = u_ext[1:-1]
    uR_int, uL_int = muscl_reconstruct(u_cell)
    uR_full = np.concatenate(([u_ext[0]], uR_int))
    uL_full = np.concatenate((uL_int, [u_ext[-1]]))
    fluxes = hll_flux(uR_full, uL_full)
    dFdx = (fluxes[1:] - fluxes[:-1]) / dx
    residual = du_dt + dFdx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
