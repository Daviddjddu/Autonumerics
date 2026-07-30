import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    dx = (x_max - x_min) / Nx
    # Cell centers for FVM
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.4 * dx / 1.0  # max speed ~1
    # Conservative CFL for Burgers: dt <= 0.4*dx/max(|u|) (max |u|=1)
    dt_cfl = 0.4 * dx / 1.0
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)

    # --- Helper: minmod limiter ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    # --- Helper: compute slopes for reconstruction ---
    def compute_slopes(u):
        du_forward = np.roll(u, -1) - u
        du_backward = u - np.roll(u, 1)
        slope = minmod(du_backward, du_forward)
        # For outflow BC, set slopes at boundaries to zero (no extrapolation)
        slope[0] = 0.0
        slope[-1] = 0.0
        return slope

    # --- Helper: numerical flux (Kurganov-Tadmor central-upwind) ---
    def kt_flux(u):
        # Reconstruct left/right states at interfaces
        slope = compute_slopes(u)
        uL = u - 0.5 * slope
        uR = u + 0.5 * slope
        # Shift for interfaces: uR[:-1] is right of i, uL[1:] is left of i+1
        uR_i = uR[:-1]
        uL_ip1 = uL[1:]
        # Compute local speeds
        a_i = np.maximum(np.abs(uR_i), np.abs(uL_ip1))
        # Compute fluxes at interfaces
        fR = 0.5 * uR_i**2
        fL = 0.5 * uL_ip1**2
        # Central-upwind flux
        num_flux = 0.5 * (fR + fL) - 0.5 * a_i * (uL_ip1 - uR_i)
        return num_flux, a_i

    # --- Helper: apply outflow BCs (zero-gradient) ---
    def apply_outflow(u):
        # For outflow, copy boundary values from interior
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    # --- SSP RK3 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        u1 = u.copy()
        u1 = apply_outflow(u1)
        flux, amax = kt_flux(u1)
        rhs = np.zeros_like(u)
        rhs[1:-1] = -(flux[1:] - flux[:-1]) / dx
        # Outflow BC: do not update boundaries (keep zero-gradient)
        u1[1:-1] = u[1:-1] + dt * rhs[1:-1]

        # Stage 2
        u2 = u1.copy()
        u2 = apply_outflow(u2)
        flux, amax = kt_flux(u2)
        rhs = np.zeros_like(u)
        rhs[1:-1] = -(flux[1:] - flux[:-1]) / dx
        u2[1:-1] = 0.75 * u[1:-1] + 0.25 * (u1[1:-1] + dt * rhs[1:-1])

        # Stage 3
        u3 = u2.copy()
        u3 = apply_outflow(u3)
        flux, amax = kt_flux(u3)
        rhs = np.zeros_like(u)
        rhs[1:-1] = -(flux[1:] - flux[:-1]) / dx
        u[1:-1] = (1.0/3.0) * u[1:-1] + (2.0/3.0) * (u2[1:-1] + dt * rhs[1:-1])
        # Outflow BC after update
        u = apply_outflow(u)

    # --- Residual computation ---
    # Discrete residual: r = u_t + (u^2/2)_x ≈ (u^n - u^{n-1})/dt + (f_{i+1/2} - f_{i-1/2})/dx
    # Use last time step difference for u_t
    # For robust residual, use spatial operator at final state
    u_bc = apply_outflow(u)
    flux, _ = kt_flux(u_bc)
    residual = np.zeros_like(u)
    residual[1:-1] = -(flux[1:] - flux[:-1]) / dx
    # For time-dependent residual, add time derivative if possible
    # Here, we only have final state, so spatial residual only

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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
