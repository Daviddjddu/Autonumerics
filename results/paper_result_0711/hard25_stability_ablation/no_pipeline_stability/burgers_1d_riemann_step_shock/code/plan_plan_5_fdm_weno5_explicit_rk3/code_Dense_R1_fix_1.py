import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # --- Time stepping parameters ---
    t0 = 0.0
    t_final = None
    # Use explicit time interval from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # Conservative CFL for Burgers: dt <= 0.4 * dx / max(|u|), but use a more robust value for stability
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    max_u = 1.0  # initial max |u|, will update adaptively
    cfl_safety = 0.3  # more conservative than 0.4 for robustness
    dt_cfl = cfl_safety * dx / max_u
    if dt_plan is None:
        dt = dt_cfl
    else:
        dt = min(dt_plan, dt_cfl)
    # Reduce dt further for robustness if needed
    dt = min(dt, 0.25 * dx / max_u)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            # Safe eval: only np, x allowed
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")
    # For outflow: zero-gradient at boundaries

    # --- WENO5 reconstruction for Burgers flux ---
    def weno5_flux(u):
        # Compute numerical flux at cell interfaces using WENO5
        # u: shape (Nx,)
        # Returns: flux at interfaces, shape (Nx+1,)
        eps = 1e-6
        f = 0.5 * u**2  # Burgers flux

        # Compute local speeds for Lax-Friedrichs flux splitting
        a = np.max(np.abs(u)) + 1e-12

        # Lax-Friedrichs flux splitting
        f_plus  = 0.5 * (f + a * u)
        f_minus = 0.5 * (f - a * u)

        # Pad for stencil
        fp = np.pad(f_plus, (3,3), mode='edge')
        fm = np.pad(f_minus, (3,3), mode='edge')

        # Left-biased (for f_plus)
        flux_plus = np.zeros(Nx+1)
        for i in range(Nx+1):
            vmm = fp[i  ]
            vm  = fp[i+1]
            v   = fp[i+2]
            vp  = fp[i+3]
            vpp = fp[i+4]
            vppp= fp[i+5]
            # Smoothness indicators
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
            # Candidate stencils
            f0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
            f1 = (-1/6)*vm + (5/6)*v + (1/3)*vp
            f2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
            flux_plus[i] = w0*f0 + w1*f1 + w2*f2

        # Right-biased (for f_minus)
        flux_minus = np.zeros(Nx+1)
        for i in range(Nx+1):
            vmm = fm[i+5]
            vm  = fm[i+4]
            v   = fm[i+3]
            vp  = fm[i+2]
            vpp = fm[i+1]
            vppp= fm[i  ]
            # Smoothness indicators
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
            # Candidate stencils
            f0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
            f1 = (-1/6)*vm + (5/6)*v + (1/3)*vp
            f2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
            flux_minus[i] = w0*f0 + w1*f1 + w2*f2

        flux = flux_plus + flux_minus
        return flux

    # --- Outflow boundary helper ---
    def apply_outflow(u):
        # Outflow: zero-gradient at boundaries
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    # --- RHS function for Burgers ---
    def rhs(u):
        # Compute du/dt = -dF/dx
        flux = weno5_flux(u)
        dudt = -(flux[1:] - flux[:-1]) / dx
        # Apply outflow BCs
        dudt[0] = 0.0
        dudt[-1] = 0.0
        return dudt

    # --- SSP RK3 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Update dt adaptively for stability (CFL) if needed
        max_u = np.max(np.abs(u))
        if max_u > 1e-12:
            dt_cfl = cfl_safety * dx / max_u
            if dt > dt_cfl:
                dt = dt_cfl
        # Stage 1
        k1 = rhs(u)
        u1 = u + dt * k1
        u1 = apply_outflow(u1)
        # Stage 2
        k2 = rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        u2 = apply_outflow(u2)
        # Stage 3
        k3 = rhs(u2)
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        u_new = apply_outflow(u_new)
        u = u_new

    # --- Residual computation ---
    # Use discrete residual at final state: r = (f_x)
    f = 0.5 * u**2
    residual = np.zeros_like(u)
    # Interior: central difference
    residual[2:-2] = (-(f[4:] - 8*f[3:-1] + 8*f[1:-3] - f[0:-4]) / (12*dx))
    # Near boundaries: 2nd order
    residual[0] = -(f[1] - f[0]) / dx
    residual[1] = -(f[2] - f[0]) / (2*dx)
    residual[-2] = -(f[-1] - f[-3]) / (2*dx)
    residual[-1] = -(f[-1] - f[-2]) / dx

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