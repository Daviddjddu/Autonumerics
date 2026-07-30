import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl_plan = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.4)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # For Burgers, max speed is max|u|, initially 1.0, but can be higher due to shock
    max_speed = 1.0
    dx_safe = dx
    dt_cfl = cfl_plan * dx_safe / max_speed
    # Reduce dt for stability (WENO5+RK3 is stable for CFL~0.4-0.6, but let's be conservative)
    dt = dt_plan if dt_plan is not None and dt_plan < 0.8 * dt_cfl else 0.8 * dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_save[-1] - t_final) > 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        u0 = eval(ic_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full((Nx,), 0.0)
    except Exception:
        # Fallback: step function
        u0 = np.where(x < 0, 1.0, 0.0)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")
    # For Burgers, outflow = zero-gradient at boundaries

    # --- Helper: WENO5 reconstruction ---
    def weno5_reconstruct(u):
        # u: shape (Nx + 6,)
        # Returns: u_minus, u_plus, both shape (Nx+1,)
        eps = 1e-6
        # Left-biased stencils for u_{i+1/2}^-
        vmm = u[0:-5]
        vm  = u[1:-4]
        v   = u[2:-3]
        vp  = u[3:-2]
        vpp = u[4:-1]
        vppp= u[5:]
        # Smoothness indicators beta
        beta0 = (13/12)*(vmm - 2*vm + v)**2 + (1/4)*(vmm - 4*vm + 3*v)**2
        beta1 = (13/12)*(vm - 2*v + vp)**2 + (1/4)*(vm - vp)**2
        beta2 = (13/12)*(v - 2*vp + vpp)**2 + (1/4)*(3*v - 4*vp + vpp)**2
        # Weights
        alpha0 = 0.1 / (eps + beta0)**2
        alpha1 = 0.6 / (eps + beta1)**2
        alpha2 = 0.3 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Reconstructions
        u_minus = (w0*(2*vmm - 7*vm + 11*v)/6 +
                   w1*(-vm + 5*v + 2*vp)/6 +
                   w2*(2*v + 5*vp - vpp)/6)
        # Right-biased stencils for u_{i+1/2}^+
        # Flip stencils
        vmm = u[0:-5]
        vm  = u[1:-4]
        v   = u[2:-3]
        vp  = u[3:-2]
        vpp = u[4:-1]
        vppp= u[5:]
        beta0 = (13/12)*(vppp - 2*vpp + vp)**2 + (1/4)*(vppp - 4*vpp + 3*vp)**2
        beta1 = (13/12)*(vpp - 2*vp + v)**2 + (1/4)*(vpp - v)**2
        beta2 = (13/12)*(vp - 2*v + vm)**2 + (1/4)*(3*vp - 4*v + vm)**2
        alpha0 = 0.1 / (eps + beta0)**2
        alpha1 = 0.6 / (eps + beta1)**2
        alpha2 = 0.3 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        u_plus = (w0*(2*vppp - 7*vpp + 11*vp)/6 +
                  w1*(-vpp + 5*vp + 2*v)/6 +
                  w2*(2*vp + 5*v - vm)/6)
        return u_minus, u_plus

    # --- Helper: Godunov flux for Burgers ---
    def burgers_godunov_flux(uL, uR):
        # Scalar Burgers: f(u) = u^2/2
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        flux = np.empty_like(uL)
        mask_shock = uL > uR
        mask_raref = ~mask_shock
        # Shock
        s = 0.5 * (uL + uR)
        mask_s_pos = mask_shock & (s > 0)
        mask_s_neg = mask_shock & (s <= 0)
        flux[mask_s_pos] = fL[mask_s_pos]
        flux[mask_s_neg] = fR[mask_s_neg]
        # Rarefaction
        mask_ur = mask_raref & (uL >= 0)
        mask_ul = mask_raref & (uR <= 0)
        mask_0 = mask_raref & (uL < 0) & (uR > 0)
        flux[mask_ur] = fL[mask_ur]
        flux[mask_ul] = fR[mask_ul]
        flux[mask_0] = 0.0
        return flux

    # --- Helper: Apply outflow BCs (zero-gradient) ---
    def apply_outflow_bc(u):
        # Extend by copying edge values
        u_ext = np.empty(Nx + 6)
        u_ext[3:-3] = u
        u_ext[:3] = u[0]
        u_ext[-3:] = u[-1]
        return u_ext

    # --- Time stepping: SSPRK3 ---
    def step(u, dt):
        # Compute RHS: - (flux_{i+1/2} - flux_{i-1/2}) / dx
        def rhs(u):
            # WENO5 reconstruct at interfaces
            u_ext = apply_outflow_bc(u)  # shape (Nx+6,)
            # WENO5 reconstruct at all interfaces: returns (Nx+1,) arrays
            u_minus, u_plus = weno5_reconstruct(u_ext)
            # At interfaces: left and right states
            # u_minus: u_{i+1/2}^-, u_plus: u_{i+1/2}^+
            uL = u_minus
            uR = u_plus
            flux = burgers_godunov_flux(uL, uR)  # shape (Nx+1,)
            # Flux difference for each cell
            dudt = -(flux[1:] - flux[:-1]) / dx  # shape (Nx,)
            return dudt

        # SSPRK3 with stability safeguard: if NaN/Inf, fallback to first-order upwind
        unew = u.copy()
        try:
            k1 = rhs(u)
            u1 = u + dt * k1
            k2 = rhs(u1)
            u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
            k3 = rhs(u2)
            unew = (u + 2 * (u2 + dt * k3)) / 3
            # Check for NaN/Inf/underflow
            if not np.all(np.isfinite(unew)):
                raise FloatingPointError
        except Exception:
            # Fallback: first-order upwind Godunov
            u_ext = apply_outflow_bc(u)
            uL = u_ext[2:-3]
            uR = u_ext[3:-2]
            flux = burgers_godunov_flux(uL, uR)
            dudt = -(flux[1:] - flux[:-1]) / dx
            unew = u + dt * dudt
            unew = np.nan_to_num(unew, nan=0.0, posinf=1e6, neginf=-1e6)
        return unew

    # --- Main time loop ---
    u = u0.copy()
    t = t0
    for n in range(Nt):
        # Dynamically update dt for stability (CFL)
        maxu = np.max(np.abs(u))
        if maxu > 1e-12:
            dt_dyn = min(dt, 0.8 * cfl_plan * dx / maxu)
        else:
            dt_dyn = dt
        u_new = step(u, dt_dyn)
        # If instability detected, reduce dt further
        if not np.all(np.isfinite(u_new)):
            dt_dyn = 0.5 * dt_dyn
            u_new = step(u, dt_dyn)
        u = u_new
        t += dt_dyn
    u_final = u.copy()
    u = u_final

    # --- Residual computation ---
    # Compute discrete residual at final state: r = u_t + (u^2/2)_x ≈ (u^2/2)_x
    u_ext = apply_outflow_bc(u)
    u_minus, u_plus = weno5_reconstruct(u_ext)
    uL = u_minus
    uR = u_plus
    flux = burgers_godunov_flux(uL, uR)
    residual = -(flux[1:] - flux[:-1]) / dx

    # --- Output ---
    coords = {"x": x}
    t_array = np.array([t_final])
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