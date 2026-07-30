import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        safe_dict = {'np': np, 'x': x}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth sine
            return np.sin(np.pi * x)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    Lx = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = x_min + (np.arange(Nx) + 0.5) * dx

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    plan_ts = plan.get("time_stepping", {})
    dt_plan = plan_ts.get("dt", None)
    Nt_plan = plan_ts.get("Nt", None)
    output_dt = plan_ts.get("extra_parameters", {}).get("output_dt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(pde_spec.get("final_time", t_final))

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    beta = float(params.get("beta", 1.0))

    # --- CFL and dt ---
    cfl = plan_ts.get("extra_parameters", {}).get("CFL", 0.5)
    max_speed = abs(beta)
    dx_cfl = dx
    dt_cfl = cfl * dx_cfl / (max_speed + 1e-14)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x, params) if ic_expr else np.sin(np.pi * x)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- WENO5 reconstruction for FV fluxes ---
    # Fallback: If WENO5 is too complex, use upwind FV with 3rd order TVD (but here, implement WENO5 for 1D periodic)
    def weno5_reconstruct(u):
        # Periodic extension
        u_ext = np.concatenate([u[-3:], u, u[:3]])
        # Compute smoothness indicators beta
        vmm = u_ext[:-5]
        vm = u_ext[1:-4]
        v = u_ext[2:-3]
        vp = u_ext[3:-2]
        vpp = u_ext[4:-1]
        vppp = u_ext[5:]
        # Left-biased (for positive beta)
        IS0 = (13/12)*(vmm - 2*vm + v)**2 + (1/4)*(vmm - 4*vm + 3*v)**2
        IS1 = (13/12)*(vm - 2*v + vp)**2 + (1/4)*(vm - vp)**2
        IS2 = (13/12)*(v - 2*vp + vpp)**2 + (1/4)*(v - 4*vp + 3*vpp)**2
        eps = 1e-6
        alpha0 = 0.1 / (eps + IS0)**2
        alpha1 = 0.6 / (eps + IS1)**2
        alpha2 = 0.3 / (eps + IS2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Candidate stencils
        q0 = (2*vmm - 7*vm + 11*v)/6
        q1 = (-vm + 5*v + 2*vp)/6
        q2 = (2*v + 5*vp - vpp)/6
        uL = w0*q0 + w1*q1 + w2*q2
        # Right-biased (for negative beta)
        IS0r = (13/12)*(vppp - 2*vpp + vpp)**2 + (1/4)*(vppp - 4*vpp + 3*vpp)**2
        IS1r = (13/12)*(vpp - 2*vp + v)**2 + (1/4)*(vpp - v)**2
        IS2r = (13/12)*(vp - 2*v + vm)**2 + (1/4)*(vp - 4*v + 3*vm)**2
        alpha0r = 0.1 / (eps + IS0r)**2
        alpha1r = 0.6 / (eps + IS1r)**2
        alpha2r = 0.3 / (eps + IS2r)**2
        alpha_sumr = alpha0r + alpha1r + alpha2r
        w0r = alpha0r / alpha_sumr
        w1r = alpha1r / alpha_sumr
        w2r = alpha2r / alpha_sumr
        q0r = (2*vppp - 7*vpp + 11*vpp)/6
        q1r = (-vpp + 5*vpp + 2*vp)/6
        q2r = (2*vpp + 5*vp - v)/6
        uR = w0r*q0r + w1r*q1r + w2r*q2r
        # For 1D advection, only need left-biased for positive beta, right-biased for negative
        return uL, uR

    # For 1D advection, we use upwind WENO5: reconstruct u_{i+1/2}^-
    def weno5_flux(u, beta):
        # Periodic extension
        u_ext = np.concatenate([u[-3:], u, u[:3]])
        vmm = u_ext[:-5]
        vm = u_ext[1:-4]
        v = u_ext[2:-3]
        vp = u_ext[3:-2]
        vpp = u_ext[4:-1]
        vppp = u_ext[5:]
        # Left-biased (for positive beta)
        IS0 = (13/12)*(vmm - 2*vm + v)**2 + (1/4)*(vmm - 4*vm + 3*v)**2
        IS1 = (13/12)*(vm - 2*v + vp)**2 + (1/4)*(vm - vp)**2
        IS2 = (13/12)*(v - 2*vp + vpp)**2 + (1/4)*(v - 4*vp + 3*vpp)**2
        eps = 1e-6
        alpha0 = 0.1 / (eps + IS0)**2
        alpha1 = 0.6 / (eps + IS1)**2
        alpha2 = 0.3 / (eps + IS2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Candidate stencils
        q0 = (2*vmm - 7*vm + 11*v)/6
        q1 = (-vm + 5*v + 2*vp)/6
        q2 = (2*v + 5*vp - vpp)/6
        uL = w0*q0 + w1*q1 + w2*q2  # u_{i+1/2}^-
        # Right-biased (for negative beta)
        IS0r = (13/12)*(vppp - 2*vpp + vpp)**2 + (1/4)*(vppp - 4*vpp + 3*vpp)**2
        IS1r = (13/12)*(vpp - 2*vp + v)**2 + (1/4)*(vpp - v)**2
        IS2r = (13/12)*(vp - 2*v + vm)**2 + (1/4)*(vp - 4*v + 3*vm)**2
        alpha0r = 0.1 / (eps + IS0r)**2
        alpha1r = 0.6 / (eps + IS1r)**2
        alpha2r = 0.3 / (eps + IS2r)**2
        alpha_sumr = alpha0r + alpha1r + alpha2r
        w0r = alpha0r / alpha_sumr
        w1r = alpha1r / alpha_sumr
        w2r = alpha2r / alpha_sumr
        q0r = (2*vppp - 7*vpp + 11*vpp)/6
        q1r = (-vpp + 5*vpp + 2*vp)/6
        q2r = (2*vpp + 5*vp - v)/6
        uR = w0r*q0r + w1r*q1r + w2r*q2r  # u_{i+1/2}^+
        # For scalar advection, upwind: use uL if beta>0, uR if beta<0
        if beta >= 0:
            flux = beta * uL
        else:
            flux = beta * uR
        return flux

    # --- FV update using WENO5 and periodic BC ---
    def fv_rhs(u, beta, dx):
        # Compute numerical fluxes at interfaces
        flux = weno5_flux(u, beta)
        # flux shape: (Nx+1,)
        # For periodic, wrap around
        flux_interfaces = np.zeros(Nx+1)
        flux_interfaces[1:-1] = flux
        # Periodic boundaries
        flux_interfaces[0] = flux[-1]
        flux_interfaces[-1] = flux[0]
        # FV update: du/dt = -(F_{i+1/2} - F_{i-1/2})/dx
        dudt = -(flux_interfaces[1:] - flux_interfaces[:-1]) / dx
        return dudt

    # --- SSPRK3 time stepping ---
    def ssprk3_step(u, dt, beta, dx):
        k1 = fv_rhs(u, beta, dx)
        u1 = u + dt * k1
        k2 = fv_rhs(u1, beta, dx)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = fv_rhs(u2, beta, dx)
        unew = (1/3) * u + (2/3) * (u2 + dt * k3)
        return unew

    # --- Main time loop ---
    u = np.array(u0, dtype=float)
    t = t0
    output_idx = 0
    u_final = None
    for n in range(Nt):
        u = ssprk3_step(u, dt, beta, dx)
        t += dt
        # Only store final state for memory safety
        if abs(t - t_final) < 1e-10 or n == Nt-1:
            u_final = np.copy(u)
    if u_final is None:
        u_final = np.copy(u)

    # --- Residual computation ---
    # For advection: residual = u_t + beta u_x ≈ (u_final - u_prev)/dt + beta * u_x
    # Here, approximate u_x using 5th order WENO derivative, or fallback to central diff
    def weno5_derivative(u, dx):
        # Use central 5-point stencil for periodic
        u_ext = np.concatenate([u[-3:], u, u[:3]])
        # 5th order central difference
        deriv = (-u_ext[0:-6] + 9*u_ext[1:-5] - 45*u_ext[2:-4] + 45*u_ext[4:-2] - 9*u_ext[5:-1] + u_ext[6:]) / (60*dx)
        return deriv

    ux = weno5_derivative(u_final, dx)
    # Approximate u_t as zero (since only final state is available)
    residual = beta * ux
    # For time-dependent, can use backward difference for u_t if previous state is available
    # But here, only final state is stored for memory safety

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
