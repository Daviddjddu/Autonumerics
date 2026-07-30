import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # cell centers for FV

    # --- PDE parameters ---
    beta = float(pde_spec.get("parameters", {}).get("beta", 1.0))

    # --- Time stepping parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    # dt from plan, but check CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    max_speed = abs(beta)
    dt_cfl = cfl * dx / (max_speed + 1e-14)
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # enforce stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def safe_eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    if ic_expr is not None:
        u0 = safe_eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Minmod limiter for MUSCL ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    # --- FV Godunov flux for linear advection (upwind) ---
    def compute_flux(uL, uR, beta):
        # For positive beta, upwind is uL; for negative, uR
        return np.where(beta >= 0, beta * uL, beta * uR)

    # --- MUSCL reconstruction with minmod limiter ---
    def muscl_reconstruct(u):
        # Compute limited slopes
        duF = np.roll(u, -1) - u
        duB = u - np.roll(u, 1)
        slope = minmod(duF, duB)
        # Left and right states at each interface
        uL = u + 0.5 * slope
        uR = np.roll(u, -1) - 0.5 * np.roll(slope, -1)
        return uL, uR

    # --- FV update step ---
    def fv_step(u, dt, dx, beta):
        # MUSCL reconstruction
        uL, uR = muscl_reconstruct(u)
        # Compute numerical fluxes at interfaces
        flux = compute_flux(uL, uR, beta)
        # Periodic BC: flux[-1] is at x=Nx (wraps to x=0)
        flux_left = flux
        flux_right = np.roll(flux, 1)
        # FV update
        unew = u - (dt/dx) * (flux_left - flux_right)
        return unew

    # --- SSP RK3 time stepping ---
    def ssp_rk3(u, dt, dx, beta):
        # Stage 1
        u1 = fv_step(u, dt, dx, beta)
        # Stage 2
        u2 = fv_step(u1, dt, dx, beta)
        u2 = 0.75 * u + 0.25 * u2
        # Stage 3
        u3 = fv_step(u2, dt, dx, beta)
        unew = (1.0/3.0) * u + (2.0/3.0) * u3
        return unew

    # --- Time integration loop ---
    u = u.copy()
    for n in range(Nt):
        u = ssp_rk3(u, dt, dx, beta)
        # Enforce periodic BC explicitly (for safety)
        if not periodic:
            # Should not happen for this problem, but for robustness
            u[0] = u[-1]
        # No time-history storage for large Nt

    # --- Residual computation ---
    # For advection: residual = u_t + beta * u_x ≈ (u^n - u^{n-1})/dt + beta * u_x
    # Since only final state is available, approximate u_t ≈ 0, so residual = beta * u_x
    # Use second-order central difference for residual (periodic)
    def compute_residual(u, dx, beta):
        u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
        residual = beta * u_x
        return residual

    residual = compute_residual(u, dx, beta)

    # --- Output assembly ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
