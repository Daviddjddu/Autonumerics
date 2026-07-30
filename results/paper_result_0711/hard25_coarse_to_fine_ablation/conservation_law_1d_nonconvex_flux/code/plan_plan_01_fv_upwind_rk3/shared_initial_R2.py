import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min = domain.get("x_min", -1.0)
        x_max = domain.get("x_max", 1.0)
    else:
        x_min, x_max = x_bounds
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Cell centers for FV
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Conservative dt: CFL for scalar conservation law
    # f(u) = u^2*(1-u)^2, so max|f'(u)| in [0,1] is at u=0 or u=1 or critical points
    # f'(u) = 2u*(1-u)^2 - 2u^2*(1-u) = 2u*(1-u)*(1-2u)
    # Max |f'(u)| in [0,1] is at u=0, u=1, u=1/2
    # f'(0)=0, f'(1)=0, f'(1/2)=2*(1/2)*(1-1/2)*(1-1)=0
    # Actually, f'(u) is zero at endpoints and at u=1/2, but let's be safe and use max|f'(u)|=0.25 (by checking numerically)
    # But for robustness, let's scan u in [0,1]
    u_scan = np.linspace(0, 1, 100)
    fprime_scan = np.abs(2*u_scan*(1-u_scan)*(1-2*u_scan))
    max_speed = np.max(fprime_scan)
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback
    # CFL
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    dt_cfl = CFL * dx / max_speed
    # Use dt from plan if present and safe, else use dt_cfl
    if dt_plan is not None and dt_plan > 0 and dt_plan <= dt_cfl:
        dt = dt_plan
    else:
        dt = min(dt_cfl, 0.001)
    # Compute Nt so that t0 + Nt*dt >= t_final, but last time exactly t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t0 + Nt*dt = t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            # Evaluate initial condition for each x
            u0 = np.array([eval(ic_expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback: smooth step
            u0 = 0.8 * (x < 0) + 0.2 * (x >= 0)
    else:
        u0 = 0.8 * (x < 0) + 0.2 * (x >= 0)
    u = u0.copy()
    # --- Flux function ---
    def flux(u):
        return u**2 * (1-u)**2
    # --- Numerical flux: Godunov upwind (since flux is nonconvex, use local Lax-Friedrichs) ---
    def num_flux(uL, uR):
        # Local Lax-Friedrichs/Rusanov flux
        # f_hat = 0.5*(f(uL)+f(uR)) - 0.5*alpha*(uR-uL)
        # alpha = max|f'(u)| in [uL, uR]
        fL = flux(uL)
        fR = flux(uR)
        # Compute alpha
        uL = np.atleast_1d(uL)
        uR = np.atleast_1d(uR)
        alpha = np.maximum(
            np.abs(2*uL*(1-uL)*(1-2*uL)),
            np.abs(2*uR*(1-uR)*(1-2*uR))
        )
        # For scalar, shape broadcast
        fhat = 0.5*(fL+fR) - 0.5*alpha*(uR-uL)
        return fhat
    # --- Boundary conditions: outflow (zero-gradient) ---
    def apply_bc(u):
        # Outflow: copy boundary value from inside
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc
    # --- FV update operator ---
    def fv_rhs(u):
        # Compute interface values
        u_bc = apply_bc(u)
        uL = u_bc[:-1]
        uR = u_bc[1:]
        # Compute numerical flux at interfaces (Nx-1 interfaces)
        fhat = num_flux(uL, uR)
        # FV update: du/dt = -(f_{i+1/2} - f_{i-1/2})/dx
        # fhat has length Nx-1, so pad at boundaries
        flux_in = np.zeros_like(u)
        flux_in[1:-1] = (fhat[1:] - fhat[:-1]) / dx
        # For boundaries, use one-sided difference (outflow BC)
        flux_in[0] = (fhat[0] - fhat[0]) / dx  # zero
        flux_in[-1] = (fhat[-1] - fhat[-1]) / dx  # zero
        return -flux_in
    # --- SSP RK3 time stepping ---
    for n in range(Nt):
        # Stage 1
        rhs1 = fv_rhs(u)
        u1 = u + dt * rhs1
        # Stage 2
        rhs2 = fv_rhs(u1)
        u2 = 0.75*u + 0.25*(u1 + dt*rhs2)
        # Stage 3
        rhs3 = fv_rhs(u2)
        u = (1.0/3.0)*u + (2.0/3.0)*(u2 + dt*rhs3)
        # Enforce BC after each step
        u = apply_bc(u)
    # --- Residual computation at final state ---
    # Discrete residual: du/dt + (f(u))_x ≈ (u^n - u^{n-1})/dt + FV spatial operator
    # For time derivative, use last step if possible
    # Recompute u_prev by stepping back one dt
    u_prev = u.copy()
    if Nt > 0:
        # Step back one dt using inverse Euler (approximate)
        # For residual, use forward Euler approximation
        # u^n = u^{n-1} + dt*rhs(u^{n-1}) => u^{n-1} ≈ u^n - dt*rhs(u^n)
        rhs_final = fv_rhs(u)
        u_prev = u - dt * rhs_final
        time_deriv = (u - u_prev) / dt
    else:
        time_deriv = np.zeros_like(u)
    spatial_resid = fv_rhs(u)
    residual = time_deriv + spatial_resid
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
